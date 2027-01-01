# LLM Provider Adapter

A small async client for OpenAI's Chat Completions, Responses and Embeddings APIs.

## Reuse in another project

1. Copy the `llm_provider` folder into your project.
2. Install `openai` (version 3) and `pydantic`.
3. Set `OPENAI_API_KEY`, or pass `api_key=` when creating a client. A `.env` file is not read for you.

The package imports nothing from the application around it, and logs through the standard `logging` module.
The examples below assume the folder is importable as `llm_provider`.

A runnable step-by-step guide is in [llm_provider_walkthrough.ipynb](llm_provider_walkthrough.ipynb).

## Quick start

```python
import asyncio

from llm_provider import LLMConfig, OpenAIClient


async def main() -> None:
    # 1. Choose the model and settings.
    config = LLMConfig(model_name="gpt-4o", max_output_tokens=500)
    # 2. Create the client.
    client = OpenAIClient(config)
    try:
        # 3. Send messages and read the reply.
        reply = await client.execute_chat_completion(
            [{"role": "user", "content": "What is metformin?"}]
        )
        print(reply.content)
    finally:
        # 4. Release the connection.
        await client.close()


asyncio.run(main())
```

## Other operations

Run these inside an `async` function, with a `client` created as above.

```python
# Streaming text.
stream = await client.execute_chat_completion(
    [{"role": "user", "content": "Say hello."}], stream=True
)
async for piece in stream:
    print(piece, end="")

# Responses API: returns the OpenAI SDK object.
response = await client.execute_responses_api("Summarise metformin.")
print(response.output_text)
```

```python
# Typed JSON reply.
from pydantic import BaseModel, ConfigDict

from llm_provider import ask_model_for_structured_json


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")  # required by OpenAI's strict mode
    summary: str


answer = await ask_model_for_structured_json(
    client, "gpt-4o", "Answer briefly.", "What is metformin?", Answer
)
```

```python
# Embeddings.
from llm_provider import OpenAITextEmbeddingClient

embeddings = OpenAITextEmbeddingClient("text-embedding-3-small", dimensions=768)
vector = await embeddings.create_text_embedding("metformin")
await embeddings.close()
```

## Settings (`LLMConfig`)

| Field | Purpose |
| --- | --- |
| `model_name` | Model to call |
| `temperature` | 0 to 2; lower is more predictable (default 0.7) |
| `max_output_tokens` | Longest reply; sent to Chat Completions as `max_completion_tokens` |
| `top_p`, `frequency_penalty`, `presence_penalty`, `stop` | Passed to Chat Completions when set |
| `timeout_seconds` | Network wait for one attempt (default 60) |
| `max_retries` | Extra attempts after a timeout, rate limit or server error (default 2) |

The sampling settings apply to Chat Completions only. Responses API calls use the model name and
the options you pass to the call. `OpenAITextEmbeddingClient` takes `timeout_seconds` and
`max_retries` as arguments.

The package does not count tokens before sending. OpenAI enforces each model's context limit.

## Logging

Each successful call logs the model, latency, token counts and OpenAI request ID through the
standard `logging` module. Prompt and reply text are not logged. A stream is logged when it
completes.

## Errors

Errors from calling OpenAI inherit from `LLMProviderError`, including failures while reading a
stream.

`ask_model_for_structured_json` can also raise two errors that do **not** inherit from it, both
meaning the call worked but the reply is unusable. Catch them as well:

| Exception | Raised when |
| --- | --- |
| `RuntimeError` | The reply was cut off or is empty |
| `pydantic.ValidationError` | The reply is not valid JSON or does not match your model |

| Exception | Raised when |
| --- | --- |
| `LLMProviderInitializationError` | No API key was found |
| `LLMProviderAuthenticationError` | OpenAI rejects the key |
| `LLMProviderRateLimitError` | OpenAI still returns 429 after retries |
| `LLMProviderExecutionError` | Any other request failure |
| `LLMProviderStreamingError` | A stream fails after it started |

## Files

| File | Contents |
| --- | --- |
| [openai_client.py](openai_client.py) | `OpenAIClient`, the entry point |
| [embeddings.py](embeddings.py) | `OpenAITextEmbeddingClient` |
| [structured_output.py](structured_output.py) | `ask_model_for_structured_json` |
| [settings.py](settings.py) | `LLMConfig`, `LLMResponse` |
| [exceptions.py](exceptions.py) | Error types and OpenAI error translation |
| [request_logging.py](request_logging.py) | The log line for successful calls |
