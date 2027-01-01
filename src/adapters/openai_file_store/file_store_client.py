"""Create OpenAI vector stores and manage the files in them.

A "vector store" is a folder of documents hosted by OpenAI. Once OpenAI has
"indexed" a file (read and prepared it), a model can search it when answering.

The methods, in the order you would usually use them:

    create_vector_store                 make a new store
    upload_files_and_wait_for_indexing  add documents and wait until they are searchable
    list_vector_stores                  find a store again
    get_vector_store                    look at one store
    list_vector_store_files             see what is in it
    get_uploaded_file_info              get a file's name and size
    remove_file_and_delete_upload       take one document out
    delete_vector_store                 remove the store
    close                               release the connection

Every call goes through ``_call_openai``, which turns any failure into this package's
errors, so callers never need to know OpenAI's error classes.
"""

import asyncio
import logging
import os
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, TypeVar

from openai import AsyncOpenAI

from .exceptions import (
    FileStoreAuthenticationError,
    FileStoreError,
    FileStoreTimeoutError,
    convert_openai_error,
)
from .schema import UploadedFileInfo

logger = logging.getLogger(__name__)

ResultType = TypeVar("ResultType")

# How many files are sent to OpenAI at the same time. More is faster for many files
# but more likely to hit the rate limit. OpenAI's own upload helper also uses 5.
MAX_CONCURRENT_UPLOADS = 5


class OpenAIFileStore:
    """OpenAI vector stores and their files."""

    def __init__(
        self,
        openai_api_key: str | None = None,
        *,
        openai_client: Any | None = None,
        # "Indexing" is OpenAI reading an uploaded file (splitting it into passages and
        # preparing them for search). This is the longest we wait for it: 10 minutes.
        indexing_timeout_seconds: float = 600.0,
    ) -> None:
        """Pass ``openai_client`` to share one; otherwise a client is created.

        ``openai_api_key`` defaults to ``OPENAI_API_KEY``.
        """
        # Only close a client created here: a shared one is still in use elsewhere.
        self._owns_openai_client = openai_client is None
        if openai_client is None:
            key = openai_api_key or os.environ.get("OPENAI_API_KEY")
            if not key:
                raise FileStoreAuthenticationError("OpenAI API key is required.")
            openai_client = AsyncOpenAI(api_key=key)
        self.openai_client = openai_client
        self.indexing_timeout_seconds = indexing_timeout_seconds

    async def _call_openai(
        self, action_description: str, openai_call: Callable[[], Awaitable[ResultType]]
    ) -> ResultType:
        """Run ``openai_call``. ``action_description`` is used in error messages."""
        try:
            return await openai_call()
        except FileStoreError:
            raise
        except Exception as exc:
            raise convert_openai_error(exc, action_description) from exc

    # ------------------------------------------------------------------
    # Add documents
    # ------------------------------------------------------------------

    async def create_vector_store(self, vector_store_name: str) -> Any:
        """Create a store. OpenAI allows several stores with the same name."""

        async def create() -> Any:
            return await self.openai_client.vector_stores.create(name=vector_store_name)

        return await self._call_openai(f"create vector store {vector_store_name!r}", create)

    async def upload_files_and_wait_for_indexing(
        self,
        vector_store_id: str,
        file_paths: list[Path],
        *,
        citation_names_by_path: dict[Path, str] | None = None,
    ) -> Any:
        """Upload files, wait until they are searchable, and return the batch result.

        Citations show the name a file was uploaded with. ``citation_names_by_path`` gives a
        readable name to a file saved on disk under a generated one.
        """
        citation_names = citation_names_by_path or {}

        async def upload_and_index() -> Any:
            # Step 1: upload the files, a few at a time.
            # A semaphore is a counter of free slots: each upload takes one and gives
            # it back when done, so the others wait their turn.
            upload_slots = asyncio.Semaphore(MAX_CONCURRENT_UPLOADS)
            # return_exceptions lets every upload finish instead of stopping at the
            # first failure. Without it the others would keep running unwatched, and
            # the files they uploaded would stay in the account with nobody holding
            # their IDs.
            upload_outcomes = await asyncio.gather(
                *(
                    self._upload_one_file(
                        file_path, citation_names.get(file_path, file_path.name), upload_slots
                    )
                    for file_path in file_paths
                ),
                return_exceptions=True,
            )
            failures = [
                outcome for outcome in upload_outcomes if isinstance(outcome, BaseException)
            ]
            uploaded_files = [
                outcome for outcome in upload_outcomes if not isinstance(outcome, BaseException)
            ]
            if failures:
                # These files reached OpenAI but were never put in a store, so
                # nothing would ever find them again. Delete them, then report
                # the first failure.
                await self._delete_uploads(uploaded_files)
                raise failures[0]
            logger.info("Uploaded %d files, indexing them", len(uploaded_files))

            # Step 2: add them to the store as one group (a "batch"), so one status
            # check covers every file. Uploading alone does not put a file in a store.
            file_batch = await self.openai_client.vector_stores.file_batches.create(
                vector_store_id=vector_store_id,
                file_ids=[uploaded_file.id for uploaded_file in uploaded_files],
            )
            # Step 3: wait for indexing.
            return await self._wait_for_indexing(vector_store_id, file_batch)

        return await self._call_openai(
            f"upload {len(file_paths)} files to vector store {vector_store_id}", upload_and_index
        )

    async def _delete_uploads(self, uploaded_files: list[Any]) -> None:
        """Delete uploads that never reached a store.

        Called while another failure is already being reported, so a problem here
        is logged rather than raised: it must not hide the original failure.
        """
        for uploaded_file in uploaded_files:
            try:
                await self.openai_client.files.delete(uploaded_file.id)
            except Exception:
                logger.warning(
                    "Could not delete the unused upload %s", uploaded_file.id, exc_info=True
                )

    async def _upload_one_file(
        self, file_path: Path, citation_name: str, upload_slots: asyncio.Semaphore
    ) -> Any:
        async with upload_slots:
            with file_path.open("rb") as file_content:
                # "purpose" tells OpenAI what an upload is for. "assistants" is the
                # value for files that a model will search.
                return await self.openai_client.files.create(
                    file=(citation_name, file_content), purpose="assistants"
                )

    async def _wait_for_indexing(self, vector_store_id: str, file_batch: Any) -> Any:
        """Check once a second until no file is still being processed."""
        # A time limit stops a stuck batch from blocking the app forever.
        indexing_deadline = time.monotonic() + self.indexing_timeout_seconds
        # "file_counts" says how many files are in progress, completed or failed.
        # A failed file does not raise an error here, so callers must check "failed".
        while file_batch.file_counts.in_progress > 0:
            if time.monotonic() > indexing_deadline:
                raise FileStoreTimeoutError(
                    f"Indexing did not finish within {self.indexing_timeout_seconds:.0f} seconds"
                )
            await asyncio.sleep(1)
            file_batch = await self.openai_client.vector_stores.file_batches.retrieve(
                file_batch.id, vector_store_id=vector_store_id
            )
            file_counts = file_batch.file_counts
            logger.info(
                "Indexing: %s of %s done, %s failed",
                file_counts.completed,
                file_counts.total,
                file_counts.failed,
            )
        return file_batch

    # ------------------------------------------------------------------
    # Look at what is there
    # ------------------------------------------------------------------

    async def list_vector_stores(self) -> list[Any]:
        """Return every vector store in the account."""

        async def read() -> list[Any]:
            # OpenAI sends long lists in pages; "async for" walks through them all.
            vector_store_pages = await self.openai_client.vector_stores.list()
            return [vector_store async for vector_store in vector_store_pages]

        return await self._call_openai("list vector stores", read)

    async def get_vector_store(self, vector_store_id: str) -> Any:
        """Return one vector store."""

        async def read() -> Any:
            return await self.openai_client.vector_stores.retrieve(vector_store_id)

        return await self._call_openai(f"get vector store {vector_store_id}", read)

    async def list_vector_store_files(self, vector_store_id: str) -> list[Any]:
        """Return the file records in a store. They hold IDs and status, not names."""

        async def read() -> list[Any]:
            file_pages = await self.openai_client.vector_stores.files.list(
                vector_store_id=vector_store_id
            )
            return [store_file async for store_file in file_pages]

        return await self._call_openai(f"list files in vector store {vector_store_id}", read)

    async def get_uploaded_file_info(self, file_id: str) -> UploadedFileInfo:
        """Return a file's name and size."""

        async def read() -> Any:
            return await self.openai_client.files.retrieve(file_id)

        uploaded_file = await self._call_openai(f"get file {file_id}", read)
        return UploadedFileInfo(
            filename=uploaded_file.filename, size_bytes=uploaded_file.bytes or 0
        )

    # ------------------------------------------------------------------
    # Remove things. These are permanent, and act only on the ID given.
    # ------------------------------------------------------------------

    async def remove_file_and_delete_upload(self, vector_store_id: str, file_id: str) -> bool:
        """Take a file out of a store and delete the upload.

        OpenAI treats these as separate: taking a file out of a store would leave
        the uploaded copy in your account. Returns whether the upload was deleted.
        """

        async def remove() -> bool:
            await self.openai_client.vector_stores.files.delete(
                file_id, vector_store_id=vector_store_id
            )
            deletion_response = await self.openai_client.files.delete(file_id)
            return bool(getattr(deletion_response, "deleted", False))

        return await self._call_openai(
            f"remove file {file_id} from vector store {vector_store_id}", remove
        )

    async def delete_vector_store(self, vector_store_id: str) -> bool:
        """Delete a store. Returns whether OpenAI confirmed it."""

        async def delete() -> bool:
            deletion_response = await self.openai_client.vector_stores.delete(vector_store_id)
            return bool(getattr(deletion_response, "deleted", False))

        return await self._call_openai(f"delete vector store {vector_store_id}", delete)

    async def close(self) -> None:
        """Release the connection, if this object created it."""
        if self._owns_openai_client:
            await self.openai_client.close()
