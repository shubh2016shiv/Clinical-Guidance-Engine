"""Settings sent with requests, and the reply returned from Chat Completions."""

from dataclasses import dataclass


@dataclass
class LLMConfig:
    """Client settings. A value of ``None`` leaves OpenAI's own default in place."""

    model_name: str
    temperature: float | None = 0.7
    # Longest reply the model may generate.
    max_output_tokens: int | None = None
    top_p: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    stop: str | list[str] | None = None
    # How long to wait on the network before giving up on one attempt.
    timeout_seconds: float = 60.0
    # Extra attempts the SDK makes after a timeout, rate limit or server error.
    max_retries: int = 2


@dataclass
class LLMResponse:
    """A completed Chat Completions reply."""

    content: str
    model: str
    # Why generation ended, for example "stop" or "length".
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    response_id: str | None = None
