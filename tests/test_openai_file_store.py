"""Exercise the OpenAI file store adapter against a mocked SDK client."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai

from src.adapters.openai_file_store import (
    FileStoreAuthenticationError,
    FileStoreConnectionError,
    FileStoreError,
    FileStoreLocalFileError,
    FileStoreNotFoundError,
    FileStoreRateLimitError,
    FileStoreTimeoutError,
    OpenAIFileStore,
)


def make_sdk_error(error_cls):
    """Build a real OpenAI SDK exception with the fields its constructor needs."""
    request = httpx.Request("POST", "https://api.openai.com/v1/vector_stores")
    return error_cls(message="boom", response=httpx.Response(404, request=request), body=None)


class OpenAIFileStoreTests(unittest.IsolatedAsyncioTestCase):
    def make_client(self):
        return OpenAIFileStore(openai_client=MagicMock())

    async def test_not_found_becomes_not_found_error(self) -> None:
        client = self.make_client()
        client.openai_client.vector_stores.retrieve = AsyncMock(
            side_effect=make_sdk_error(openai.NotFoundError)
        )

        with self.assertRaises(FileStoreNotFoundError):
            await client.get_vector_store("vs_missing")

    async def test_authentication_failure_becomes_authentication_error(self) -> None:
        client = self.make_client()
        client.openai_client.vector_stores.list = AsyncMock(
            side_effect=make_sdk_error(openai.AuthenticationError)
        )

        with self.assertRaises(FileStoreAuthenticationError):
            await client.list_vector_stores()

    async def test_rate_limit_becomes_rate_limit_error(self) -> None:
        client = self.make_client()
        client.openai_client.vector_stores.create = AsyncMock(
            side_effect=make_sdk_error(openai.RateLimitError)
        )

        with self.assertRaises(FileStoreRateLimitError):
            await client.create_vector_store("guidelines")

    async def test_connection_failure_becomes_connection_error(self) -> None:
        client = self.make_client()
        request = httpx.Request("GET", "https://api.openai.com/v1/vector_stores")
        client.openai_client.vector_stores.list = AsyncMock(
            side_effect=openai.APIConnectionError(request=request)
        )

        with self.assertRaises(FileStoreConnectionError):
            await client.list_vector_stores()

    async def test_get_file_info_returns_the_uploaded_name_and_size(self) -> None:
        client = self.make_client()
        client.openai_client.files.retrieve = AsyncMock(
            return_value=MagicMock(filename="CKD KDIGO 2024.pdf", bytes=2_500_000)
        )

        file_info = await client.get_uploaded_file_info("file_1")

        self.assertEqual(file_info.filename, "CKD KDIGO 2024.pdf")
        self.assertEqual(file_info.size_bytes, 2_500_000)
        client.openai_client.files.retrieve.assert_awaited_once_with("file_1")

    async def test_get_file_info_reports_zero_when_the_size_is_missing(self) -> None:
        client = self.make_client()
        client.openai_client.files.retrieve = AsyncMock(
            return_value=MagicMock(filename="a.pdf", bytes=None)
        )

        self.assertEqual((await client.get_uploaded_file_info("file_1")).size_bytes, 0)

    async def test_remove_file_detaches_it_and_deletes_the_upload(self) -> None:
        client = self.make_client()
        client.openai_client.vector_stores.files.delete = AsyncMock()
        client.openai_client.files.delete = AsyncMock(return_value=MagicMock(deleted=True))

        self.assertTrue(await client.remove_file_and_delete_upload("vs_1", "file_1"))
        client.openai_client.vector_stores.files.delete.assert_awaited_once_with(
            "file_1", vector_store_id="vs_1"
        )
        client.openai_client.files.delete.assert_awaited_once_with("file_1")

    async def test_remove_file_failure_becomes_adapter_error(self) -> None:
        client = self.make_client()
        client.openai_client.vector_stores.files.delete = AsyncMock(
            side_effect=make_sdk_error(openai.NotFoundError)
        )
        client.openai_client.files.delete = AsyncMock()

        with self.assertRaises(FileStoreNotFoundError):
            await client.remove_file_and_delete_upload("vs_1", "file_missing")
        # The upload must not be deleted when detaching it failed.
        client.openai_client.files.delete.assert_not_awaited()

    async def test_unreadable_local_file_becomes_local_file_error(self) -> None:
        """A missing guideline file used to escape as a bare FileNotFoundError."""
        client = self.make_client()

        with self.assertRaises(FileStoreLocalFileError):
            await client.upload_files_and_wait_for_indexing(
                "vs_1", [Path("no_such_guideline_file.pdf")]
            )

    async def test_upload_files_and_wait_batches_and_polls_until_done(self) -> None:
        client = self.make_client()
        uploaded = [MagicMock(id="file_1"), MagicMock(id="file_2")]
        client.openai_client.files.create = AsyncMock(side_effect=uploaded)
        in_progress_batch = MagicMock(
            id="batch_1", file_counts=MagicMock(in_progress=1, completed=1, failed=0, total=2)
        )
        done_batch = MagicMock(
            id="batch_1", file_counts=MagicMock(in_progress=0, completed=2, failed=0, total=2)
        )
        client.openai_client.vector_stores.file_batches.create = AsyncMock(
            return_value=in_progress_batch
        )
        client.openai_client.vector_stores.file_batches.retrieve = AsyncMock(
            return_value=done_batch
        )

        with TemporaryDirectory() as directory:
            file_paths = [Path(directory, "a.pdf"), Path(directory, "b.pdf")]
            for file_path in file_paths:
                file_path.write_text("guideline", encoding="utf-8")

            with patch("asyncio.sleep", new=AsyncMock()):
                result = await client.upload_files_and_wait_for_indexing("vs_1", file_paths)

        self.assertEqual(client.openai_client.files.create.await_count, 2)
        client.openai_client.vector_stores.file_batches.create.assert_awaited_once_with(
            vector_store_id="vs_1", file_ids=["file_1", "file_2"]
        )
        client.openai_client.vector_stores.file_batches.retrieve.assert_awaited_once_with(
            "batch_1", vector_store_id="vs_1"
        )
        self.assertIs(result, done_batch)

    async def test_upload_uses_the_display_name_not_the_stored_name(self) -> None:
        """Chainlit stores uploads under generated names; citations must show the real one."""
        client = self.make_client()
        client.openai_client.files.create = AsyncMock(return_value=MagicMock(id="file_1"))
        client.openai_client.vector_stores.file_batches.create = AsyncMock(
            return_value=MagicMock(file_counts=MagicMock(in_progress=0))
        )

        with TemporaryDirectory() as directory:
            stored = Path(directory, "31a98535-8939-47d6.pdf")
            stored.write_text("guideline", encoding="utf-8")
            await client.upload_files_and_wait_for_indexing(
                "vs_1", [stored], citation_names_by_path={stored: "hypertension.pdf"}
            )

        uploaded_name = client.openai_client.files.create.await_args.kwargs["file"][0]
        self.assertEqual(uploaded_name, "hypertension.pdf")

    async def test_upload_falls_back_to_the_file_name_without_a_display_name(self) -> None:
        client = self.make_client()
        client.openai_client.files.create = AsyncMock(return_value=MagicMock(id="file_1"))
        client.openai_client.vector_stores.file_batches.create = AsyncMock(
            return_value=MagicMock(file_counts=MagicMock(in_progress=0))
        )

        with TemporaryDirectory() as directory:
            guideline = Path(directory, "diabetes.pdf")
            guideline.write_text("guideline", encoding="utf-8")
            await client.upload_files_and_wait_for_indexing("vs_1", [guideline])

        self.assertEqual(
            client.openai_client.files.create.await_args.kwargs["file"][0], "diabetes.pdf"
        )

    async def test_upload_files_and_wait_skips_polling_when_already_done(self) -> None:
        client = self.make_client()
        client.openai_client.files.create = AsyncMock(return_value=MagicMock(id="file_1"))
        done_batch = MagicMock(file_counts=MagicMock(in_progress=0, completed=1, failed=0, total=1))
        client.openai_client.vector_stores.file_batches.create = AsyncMock(return_value=done_batch)
        client.openai_client.vector_stores.file_batches.retrieve = AsyncMock()

        with TemporaryDirectory() as directory:
            file_path = Path(directory, "a.pdf")
            file_path.write_text("guideline", encoding="utf-8")
            result = await client.upload_files_and_wait_for_indexing("vs_1", [file_path])

        client.openai_client.vector_stores.file_batches.retrieve.assert_not_awaited()
        self.assertIs(result, done_batch)

    async def test_unexpected_failure_still_becomes_an_adapter_error(self) -> None:
        client = self.make_client()
        client.openai_client.vector_stores.list = AsyncMock(side_effect=RuntimeError("weird"))

        with self.assertRaises(FileStoreError):
            await client.list_vector_stores()

    async def test_mapped_error_keeps_the_sdk_error_as_cause(self) -> None:
        client = self.make_client()
        sdk_error = make_sdk_error(openai.NotFoundError)
        client.openai_client.vector_stores.retrieve = AsyncMock(side_effect=sdk_error)

        with self.assertRaises(FileStoreError) as caught:
            await client.get_vector_store("vs_missing")

        self.assertIs(caught.exception.__cause__, sdk_error)

    async def test_delete_store_reports_confirmation(self) -> None:
        client = self.make_client()
        client.openai_client.vector_stores.delete = AsyncMock(return_value=MagicMock(deleted=True))

        self.assertTrue(await client.delete_vector_store("vs_1"))
        client.openai_client.vector_stores.delete.assert_awaited_once_with("vs_1")

    async def test_delete_store_reports_an_unconfirmed_deletion(self) -> None:
        client = self.make_client()
        client.openai_client.vector_stores.delete = AsyncMock(return_value=object())

        self.assertFalse(await client.delete_vector_store("vs_1"))

    async def test_a_failed_upload_deletes_the_files_that_did_upload(self) -> None:
        """Otherwise the successful uploads stay in the account with nobody holding their IDs."""
        client = self.make_client()
        client.openai_client.files.create = AsyncMock(
            side_effect=[MagicMock(id="file_1"), make_sdk_error(openai.RateLimitError)]
        )
        client.openai_client.files.delete = AsyncMock()
        client.openai_client.vector_stores.file_batches.create = AsyncMock()

        with TemporaryDirectory() as directory:
            file_paths = [Path(directory, "a.pdf"), Path(directory, "b.pdf")]
            for file_path in file_paths:
                file_path.write_text("guideline", encoding="utf-8")

            with self.assertRaises(FileStoreRateLimitError):
                await client.upload_files_and_wait_for_indexing("vs_1", file_paths)

        client.openai_client.files.delete.assert_awaited_once_with("file_1")
        # Nothing was added to the store, so there is no half-filled batch to clean up.
        client.openai_client.vector_stores.file_batches.create.assert_not_awaited()

    async def test_a_failed_cleanup_does_not_hide_the_upload_failure(self) -> None:
        client = self.make_client()
        client.openai_client.files.create = AsyncMock(
            side_effect=[MagicMock(id="file_1"), make_sdk_error(openai.RateLimitError)]
        )
        client.openai_client.files.delete = AsyncMock(side_effect=RuntimeError("delete failed"))

        with TemporaryDirectory() as directory:
            file_paths = [Path(directory, "a.pdf"), Path(directory, "b.pdf")]
            for file_path in file_paths:
                file_path.write_text("guideline", encoding="utf-8")

            with self.assertRaises(FileStoreRateLimitError):
                await client.upload_files_and_wait_for_indexing("vs_1", file_paths)

    async def test_indexing_that_never_finishes_times_out(self) -> None:
        client = OpenAIFileStore(openai_client=MagicMock(), indexing_timeout_seconds=-1)
        client.openai_client.files.create = AsyncMock(return_value=MagicMock(id="file_1"))
        client.openai_client.vector_stores.file_batches.create = AsyncMock(
            return_value=MagicMock(file_counts=MagicMock(in_progress=1))
        )

        with TemporaryDirectory() as directory:
            file_path = Path(directory, "a.pdf")
            file_path.write_text("guideline", encoding="utf-8")
            with self.assertRaises(FileStoreTimeoutError):
                await client.upload_files_and_wait_for_indexing("vs_1", [file_path])

    async def test_close_only_closes_an_owned_client(self) -> None:
        borrowed = MagicMock()
        borrowed.close = AsyncMock()
        await OpenAIFileStore(openai_client=borrowed).close()
        borrowed.close.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
