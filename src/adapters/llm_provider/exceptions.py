"""Errors raised by this package, and the translation from OpenAI SDK errors.

Catch ``LLMProviderError`` to handle every failure alike, or a narrower class
when one kind of failure needs its own handling.
"""

import openai


class LLMProviderError(Exception):
    """Base class for all errors from this package."""


class LLMProviderInitializationError(LLMProviderError):
    """Setup failed before any request, for example because no API key was found."""


class LLMProviderExecutionError(LLMProviderError):
    """A request failed: error response, timeout or bad parameters."""


class LLMProviderStreamingError(LLMProviderError):
    """A stream failed part-way, so the caller may already have received some of it."""


class LLMProviderAuthenticationError(LLMProviderError):
    """OpenAI rejected the API key or credentials."""


class LLMProviderRateLimitError(LLMProviderError):
    """Too many requests, even after the SDK's retries."""


def map_openai_error(exc: Exception, message: str) -> LLMProviderError:
    """Build, without raising, the error matching ``exc``.

    Use as ``raise map_openai_error(exc, "...") from exc`` to keep the cause.
    """
    # Step 1: rejected or missing credentials.
    if isinstance(exc, openai.AuthenticationError):
        return LLMProviderAuthenticationError(f"{message}: {exc}")
    # Step 2: too many requests.
    if isinstance(exc, openai.RateLimitError):
        return LLMProviderRateLimitError(f"{message}: {exc}")
    # Step 3: everything else, including timeouts and server errors.
    return LLMProviderExecutionError(f"{message}: {exc}")
