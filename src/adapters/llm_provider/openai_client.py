"""Call OpenAI's Chat Completions and Responses APIs.

Each request follows the same steps:
1. Build the keyword arguments for the SDK.
2. Send them, letting the SDK handle timeouts and retries.
3. Translate any failure into this package's errors.
4. Log the successful call and return the result.
"""

import os
import time
from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncOpenAI

from .exceptions import (
    LLMProviderExecutionError,
    LLMProviderInitializationError,
    LLMProviderStreamingError,
    map_openai_error,
)
from .request_logging import log_request
from .settings import LLMConfig, LLMResponse


class OpenAIClient:
    """One SDK connection shared by both APIs."""

    def __init__(self, config: LLMConfig, api_key: str | None = None) -> None:
        """Create the SDK client. ``api_key`` defaults to ``OPENAI_API_KEY``."""
        # Step 1: find the API key, and fail now rather than on the first request.
        openai_api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not openai_api_key:
            raise LLMProviderInitializationError("OpenAI API key is required.")

        # Step 2: keep the settings and open the SDK client with its limits.
        self.config = config
        self.sdk_client = AsyncOpenAI(
            api_key=openai_api_key,
            timeout=config.timeout_seconds,
            max_retries=config.max_retries,
        )

    async def execute_chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        stream: bool = False,
        **request_options: Any,
    ) -> LLMResponse | AsyncIterator[str]:
        """Return a completed reply, or a stream of text.

        A stream sends nothing until it is read.
        """
        # Step 1: combine configured settings with this call's options.
        request = self._build_chat_request(messages, stream, request_options)
        if stream:
            return self._stream_chat_text(request)

        # Step 2: send the request and wait for the whole reply.
        started_at = time.perf_counter()
        try:
            completion = await self.sdk_client.chat.completions.create(**request)
        except Exception as exc:
            raise map_openai_error(exc, "Chat completion failed") from exc

        # Step 3: fail clearly if OpenAI returned no answer.
        if not completion.choices or not completion.choices[0].message:
            raise LLMProviderExecutionError("Chat completion returned no choices.")

        # Step 4: log the call, then copy the fields callers need.
        choice = completion.choices[0]
        usage = completion.usage
        log_request(
            "Chat completion",
            completion.model,
            started_at,
            usage=usage,
            request_id=getattr(completion, "_request_id", None),
        )
        return LLMResponse(
            content=choice.message.content or "",
            model=completion.model,
            finish_reason=choice.finish_reason,
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
            total_tokens=usage.total_tokens if usage else None,
            response_id=completion.id,
        )

    async def execute_responses_api(
        self,
        input_message: str | list[dict[str, Any]],
        instructions: str | None = None,
        previous_response_id: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        *,
        stream: bool = False,
        **request_options: Any,
    ) -> Any:
        """Return the OpenAI SDK response, or its events when streaming.

        The SDK objects are passed through so citations and tool calls stay available.
        ``previous_response_id`` continues an earlier conversation without resending it.
        """
        # Step 1: set the fields every request needs. Other options pass straight through.
        request = {
            "model": self.config.model_name,
            **request_options,
            "input": input_message,
            "stream": stream,
        }

        # Step 2: add optional fields only when given, because OpenAI treats a
        # missing field differently from an empty one.
        if instructions is not None:
            request["instructions"] = instructions
        if previous_response_id is not None:
            request["previous_response_id"] = previous_response_id
        if tools is not None:
            request["tools"] = tools

        # Step 3: send it, translating any SDK error.
        started_at = time.perf_counter()
        try:
            response = await self.sdk_client.responses.create(**request)
        except Exception as exc:
            raise map_openai_error(exc, "Responses API request failed") from exc

        # Step 4: wrap a stream so that failures while reading it are translated too.
        if stream:
            return self._stream_responses_events(response, request["model"], started_at)

        log_request(
            "Responses API request",
            request["model"],
            started_at,
            usage=getattr(response, "usage", None),
            request_id=getattr(response, "_request_id", None),
        )
        return response

    async def close(self) -> None:
        """Release the SDK client's network connections. Call once when finished."""
        await self.sdk_client.close()

    def _build_chat_request(
        self,
        messages: list[dict[str, str]],
        stream: bool,
        request_options: dict[str, Any],
    ) -> dict[str, Any]:
        """Return the keyword arguments for a Chat Completions call."""
        config = self.config
        # Step 1: collect the configured settings under the names the SDK expects.
        configured_options = {
            "temperature": config.temperature,
            "max_tokens": config.max_output_tokens,
            "top_p": config.top_p,
            "frequency_penalty": config.frequency_penalty,
            "presence_penalty": config.presence_penalty,
            "stop": config.stop,
        }

        # Step 2: let this call's options override them, then drop unset values.
        request = {
            name: value
            for name, value in {**configured_options, **request_options}.items()
            if value is not None
        }

        # Step 3: newer models reject "max_tokens", so send it under the new name.
        # setdefault keeps a value the caller already gave under the new name.
        if "max_tokens" in request:
            request.setdefault("max_completion_tokens", request.pop("max_tokens"))

        # Step 4: add the fields every request needs.
        request.setdefault("model", config.model_name)
        request.update(messages=messages, stream=stream)

        # Step 5: ask streams to report token counts, which they omit by default.
        if stream:
            request.setdefault("stream_options", {"include_usage": True})
        return request

    async def _stream_chat_text(self, request: dict[str, Any]) -> AsyncIterator[str]:
        """Yield each piece of text as it arrives."""
        # Step 1: start the stream. A failure here means no text was delivered.
        started_at = time.perf_counter()
        try:
            chunks = await self.sdk_client.chat.completions.create(**request)
        except Exception as exc:
            raise map_openai_error(exc, "Chat completion stream failed to start") from exc

        # Step 2: yield the text of each chunk. The last one carries only token counts.
        usage = None
        try:
            async for chunk in chunks:
                usage = getattr(chunk, "usage", None) or usage
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as exc:
            raise LLMProviderStreamingError(f"Chat completion stream failed: {exc}") from exc
        finally:
            # Step 3: release the connection, even if the caller stopped early.
            await _close_stream(chunks)

        log_request(
            "Chat completion stream",
            request["model"],
            started_at,
            usage=usage,
            request_id=_stream_request_id(chunks),
        )

    async def _stream_responses_events(
        self, events: Any, model: str, started_at: float
    ) -> AsyncIterator[Any]:
        """Yield the SDK events unchanged, translating errors raised while reading."""
        try:
            async for event in events:
                # Step 1: log on the completion event, because callers often stop reading there.
                if getattr(event, "type", None) == "response.completed":
                    log_request(
                        "Responses API stream",
                        model,
                        started_at,
                        usage=getattr(getattr(event, "response", None), "usage", None),
                        request_id=_stream_request_id(events),
                    )
                # Step 2: hand the event to the caller.
                yield event
        except Exception as exc:
            raise LLMProviderStreamingError(f"Responses API stream failed: {exc}") from exc
        finally:
            # Step 3: release the connection.
            await _close_stream(events)


async def _close_stream(stream: Any) -> None:
    """Close an SDK stream. Plain async iterators, such as test doubles, have no ``close``."""
    close = getattr(stream, "close", None)
    if close:
        await close()


def _stream_request_id(stream: Any) -> str | None:
    """Read OpenAI's request ID from a stream's HTTP response headers."""
    headers = getattr(getattr(stream, "response", None), "headers", None)
    return headers.get("x-request-id") if headers else None
