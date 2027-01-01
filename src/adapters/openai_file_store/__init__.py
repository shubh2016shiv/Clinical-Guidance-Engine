"""Manage OpenAI's hosted vector stores, which let a model search your documents.

To reuse it, copy this folder into another project and install ``openai``.
It imports nothing from the application around it. See README.md.
"""

from .client import OpenAIFileStore
from .exceptions import (
    FileStoreAuthenticationError,
    FileStoreConnectionError,
    FileStoreError,
    FileStoreLocalFileError,
    FileStoreNotFoundError,
    FileStoreRateLimitError,
    FileStoreTimeoutError,
)
from .schema import UploadedFileInfo

__all__ = [
    "FileStoreAuthenticationError",
    "FileStoreConnectionError",
    "FileStoreError",
    "FileStoreLocalFileError",
    "FileStoreNotFoundError",
    "FileStoreRateLimitError",
    "FileStoreTimeoutError",
    "OpenAIFileStore",
    "UploadedFileInfo",
]
