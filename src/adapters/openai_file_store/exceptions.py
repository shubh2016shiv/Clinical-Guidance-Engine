"""Errors raised by this package, and the translation from SDK errors.

Catch ``FileStoreError`` to handle every failure alike, or a narrower class when
one kind of failure needs its own handling.
"""

import openai


class FileStoreError(Exception):
    """Base class for all errors from this package."""


class FileStoreAuthenticationError(FileStoreError):
    """The API key is missing, rejected, or not allowed to do this."""


class FileStoreConnectionError(FileStoreError):
    """OpenAI could not be reached."""


class FileStoreNotFoundError(FileStoreError):
    """The store or file does not exist."""


class FileStoreRateLimitError(FileStoreError):
    """Too many requests."""


class FileStoreLocalFileError(FileStoreError):
    """A file on this computer could not be read."""


class FileStoreTimeoutError(FileStoreError):
    """OpenAI took too long to index the uploaded files."""


def convert_openai_error(exc: Exception, action_description: str) -> FileStoreError:
    """Build, without raising, the error matching ``exc``."""
    message = f"Failed to {action_description}: {exc}"
    if isinstance(exc, openai.AuthenticationError | openai.PermissionDeniedError):
        return FileStoreAuthenticationError(message)
    if isinstance(exc, openai.RateLimitError):
        return FileStoreRateLimitError(message)
    if isinstance(exc, openai.NotFoundError):
        return FileStoreNotFoundError(message)
    if isinstance(exc, openai.APIConnectionError):
        return FileStoreConnectionError(message)
    if isinstance(exc, OSError):
        return FileStoreLocalFileError(message)
    return FileStoreError(message)
