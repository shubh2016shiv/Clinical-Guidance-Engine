"""Create OpenAI vector stores and manage the files in them.

A "vector store" is a folder of documents hosted by OpenAI. Once OpenAI has
"indexed" a file (read and prepared it), a model can search it when answering.

The methods, in the order you would usually use them:

    create_store              make a new store
    upload_files_and_wait     add documents and wait until they are searchable
    list_stores, get_store    find a store again
    list_files, get_file_info see what is in it
    remove_file               take one document out
    delete_store              remove the store
    close                     release the connection

Every call goes through ``_run``, which turns any failure into this package's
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
    map_error,
)
from .schema import UploadedFileInfo

logger = logging.getLogger(__name__)

Result = TypeVar("Result")

# The same number of simultaneous uploads as OpenAI's own helper.
CONCURRENT_UPLOADS = 5


class OpenAIFileStore:
    """OpenAI vector stores and their files."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        openai_client: Any | None = None,
        indexing_timeout_seconds: float = 600.0,
    ) -> None:
        """Pass ``openai_client`` to share one; otherwise a client is created.

        ``api_key`` defaults to ``OPENAI_API_KEY``.
        """
        # Only close a client created here: a shared one is still in use elsewhere.
        self._owns_client = openai_client is None
        if openai_client is None:
            key = api_key or os.environ.get("OPENAI_API_KEY")
            if not key:
                raise FileStoreAuthenticationError("OpenAI API key is required.")
            openai_client = AsyncOpenAI(api_key=key)
        self.openai_client = openai_client
        self.indexing_timeout_seconds = indexing_timeout_seconds

    async def _run(self, operation: str, request: Callable[[], Awaitable[Result]]) -> Result:
        """Run ``request``. ``operation`` describes it for error messages."""
        try:
            return await request()
        except FileStoreError:
            raise
        except Exception as exc:
            raise map_error(exc, operation) from exc

    # ------------------------------------------------------------------
    # Add documents
    # ------------------------------------------------------------------

    async def create_store(self, name: str) -> Any:
        """Create a store. OpenAI allows several stores with the same name."""

        async def create() -> Any:
            return await self.openai_client.vector_stores.create(name=name)

        return await self._run(f"create vector store {name!r}", create)

    async def upload_files_and_wait(
        self,
        vector_store_id: str,
        file_paths: list[Path],
        *,
        display_names: dict[Path, str] | None = None,
    ) -> Any:
        """Upload files, wait until they are searchable, and return the batch result.

        Citations show the name a file was uploaded with. ``display_names`` gives a
        readable name to a file saved on disk under a generated one.
        """
        names = display_names or {}

        async def upload_and_index() -> Any:
            # Step 1: upload the files, a few at a time.
            slots = asyncio.Semaphore(CONCURRENT_UPLOADS)
            uploaded = await asyncio.gather(
                *(self._upload(path, names.get(path, path.name), slots) for path in file_paths)
            )
            logger.info("Uploaded %d files, indexing them", len(uploaded))

            # Step 2: add them to the store as one group.
            batch = await self.openai_client.vector_stores.file_batches.create(
                vector_store_id=vector_store_id, file_ids=[file.id for file in uploaded]
            )
            # Step 3: wait for indexing.
            return await self._wait_for_indexing(vector_store_id, batch)

        return await self._run(
            f"upload {len(file_paths)} files to vector store {vector_store_id}", upload_and_index
        )

    async def _upload(self, path: Path, name: str, slots: asyncio.Semaphore) -> Any:
        async with slots:
            with path.open("rb") as content:
                return await self.openai_client.files.create(
                    file=(name, content), purpose="assistants"
                )

    async def _wait_for_indexing(self, vector_store_id: str, batch: Any) -> Any:
        """Check once a second until no file is still being processed."""
        # A time limit stops a stuck batch from blocking the app forever.
        deadline = time.monotonic() + self.indexing_timeout_seconds
        while batch.file_counts.in_progress > 0:
            if time.monotonic() > deadline:
                raise FileStoreTimeoutError(
                    f"Indexing did not finish within {self.indexing_timeout_seconds:.0f} seconds"
                )
            await asyncio.sleep(1)
            batch = await self.openai_client.vector_stores.file_batches.retrieve(
                batch.id, vector_store_id=vector_store_id
            )
            counts = batch.file_counts
            logger.info(
                "Indexing: %s of %s done, %s failed", counts.completed, counts.total, counts.failed
            )
        return batch

    # ------------------------------------------------------------------
    # Look at what is there
    # ------------------------------------------------------------------

    async def list_stores(self) -> list[Any]:
        """Return every vector store in the account."""

        async def read() -> list[Any]:
            # OpenAI sends long lists in pages; "async for" walks through them all.
            pages = await self.openai_client.vector_stores.list()
            return [store async for store in pages]

        return await self._run("list vector stores", read)

    async def get_store(self, vector_store_id: str) -> Any:
        """Return one vector store."""

        async def read() -> Any:
            return await self.openai_client.vector_stores.retrieve(vector_store_id)

        return await self._run(f"get vector store {vector_store_id}", read)

    async def list_files(self, vector_store_id: str) -> list[Any]:
        """Return the file records in a store. They hold IDs and status, not names."""

        async def read() -> list[Any]:
            pages = await self.openai_client.vector_stores.files.list(
                vector_store_id=vector_store_id
            )
            return [file async for file in pages]

        return await self._run(f"list files in vector store {vector_store_id}", read)

    async def get_file_info(self, file_id: str) -> UploadedFileInfo:
        """Return a file's name and size."""

        async def read() -> Any:
            return await self.openai_client.files.retrieve(file_id)

        file = await self._run(f"get file {file_id}", read)
        return UploadedFileInfo(filename=file.filename, size_bytes=file.bytes or 0)

    # ------------------------------------------------------------------
    # Remove things. These are permanent, and act only on the ID given.
    # ------------------------------------------------------------------

    async def remove_file(self, vector_store_id: str, file_id: str) -> bool:
        """Take a file out of a store and delete the upload.

        OpenAI treats these as separate: taking a file out of a store would leave
        the uploaded copy in your account. Returns whether the upload was deleted.
        """

        async def remove() -> bool:
            await self.openai_client.vector_stores.files.delete(
                file_id, vector_store_id=vector_store_id
            )
            deletion = await self.openai_client.files.delete(file_id)
            return bool(getattr(deletion, "deleted", False))

        return await self._run(f"remove file {file_id} from vector store {vector_store_id}", remove)

    async def delete_store(self, vector_store_id: str) -> bool:
        """Delete a store. Returns whether OpenAI confirmed it."""

        async def delete() -> bool:
            deletion = await self.openai_client.vector_stores.delete(vector_store_id)
            return bool(getattr(deletion, "deleted", False))

        return await self._run(f"delete vector store {vector_store_id}", delete)

    async def close(self) -> None:
        """Release the connection, if this object created it."""
        if self._owns_client:
            await self.openai_client.close()
