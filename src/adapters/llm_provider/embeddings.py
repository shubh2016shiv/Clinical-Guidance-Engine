"""Turn text into OpenAI embedding vectors for similarity search."""

import os
import time

from openai import AsyncOpenAI

from .exceptions import LLMProviderInitializationError, map_openai_error
from .request_logging import log_request


class OpenAITextEmbeddingClient:
    """Create vectors with a fixed model and size."""

    def __init__(
        self,
        embedding_model_name: str,
        dimensions: int,
        api_key: str | None = None,
        *,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
    ) -> None:
        """``api_key`` defaults to ``OPENAI_API_KEY``."""
        # Step 1: find the API key, and fail now rather than on the first request.
        openai_api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not openai_api_key:
            raise LLMProviderInitializationError("OpenAI API key is required.")

        # Step 2: remember the model and vector size. The size must match the
        # vector store that receives these vectors.
        self.embedding_model_name = embedding_model_name
        self.dimensions = dimensions

        # Step 3: open a separate SDK client, so embeddings work without a chat client.
        self._sdk_client = AsyncOpenAI(
            api_key=openai_api_key, timeout=timeout_seconds, max_retries=max_retries
        )

    async def create_text_embedding(self, input_text: str) -> list[float]:
        """Return the embedding vector for ``input_text``."""
        started_at = time.perf_counter()
        try:
            # Step 1: request one vector of the configured size.
            response = await self._sdk_client.embeddings.create(
                model=self.embedding_model_name, input=input_text, dimensions=self.dimensions
            )
            # Step 2: one input was sent, so take the only result.
            vector = response.data[0].embedding
        except Exception as exc:
            raise map_openai_error(exc, "Embedding request failed") from exc

        # Step 3: log the call.
        log_request(
            "Embedding",
            self.embedding_model_name,
            started_at,
            usage=getattr(response, "usage", None),
            request_id=getattr(response, "_request_id", None),
        )
        return vector

    async def close(self) -> None:
        """Release the SDK client's network connections. Call once when finished."""
        await self._sdk_client.close()
