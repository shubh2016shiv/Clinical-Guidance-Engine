"""Log one line per successful request. Prompt and reply text are never logged."""

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)


def log_request(
    operation: str,
    model: str,
    started_at: float,
    *,
    usage: Any = None,
    request_id: str | None = None,
) -> None:
    """Record the model, latency, token counts and OpenAI request ID.

    ``started_at`` is a ``time.perf_counter()`` reading taken before the request.
    """
    # Step 1: Chat Completions and Embeddings name the input count "prompt_tokens",
    # the Responses API names it "input_tokens". The reply count differs the same way.
    input_tokens = getattr(usage, "prompt_tokens", getattr(usage, "input_tokens", None))
    output_tokens = getattr(usage, "completion_tokens", getattr(usage, "output_tokens", None))
    # Step 2: write the line. The request ID is what OpenAI support asks for.
    logger.info(
        "%s succeeded - model=%s seconds=%.2f input_tokens=%s output_tokens=%s request_id=%s",
        operation,
        model,
        time.perf_counter() - started_at,
        input_tokens,
        output_tokens,
        request_id,
    )
