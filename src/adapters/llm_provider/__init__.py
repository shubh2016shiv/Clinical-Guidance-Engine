"""A small, self-contained client for OpenAI's language and embedding models.

To reuse it, copy this folder into another project and install ``openai`` and
``pydantic``. It imports nothing from the application around it. See README.md.
"""

from .embeddings import OpenAITextEmbeddingClient
from .exceptions import (
    LLMProviderAuthenticationError,
    LLMProviderError,
    LLMProviderExecutionError,
    LLMProviderInitializationError,
    LLMProviderRateLimitError,
    LLMProviderStreamingError,
)
from .openai_client import OpenAIClient
from .settings import LLMConfig, LLMResponse
from .structured_output import ask_model_for_structured_json

__all__ = [
    "LLMConfig",
    "LLMProviderAuthenticationError",
    "LLMProviderError",
    "LLMProviderExecutionError",
    "LLMProviderInitializationError",
    "LLMProviderRateLimitError",
    "LLMProviderStreamingError",
    "LLMResponse",
    "OpenAIClient",
    "OpenAITextEmbeddingClient",
    "ask_model_for_structured_json",
]
