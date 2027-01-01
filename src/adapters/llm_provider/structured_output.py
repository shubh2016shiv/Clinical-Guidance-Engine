"""Ask a chat model for JSON that matches a Pydantic model, and return the parsed object.

The helper builds the request and validates the reply. It knows nothing about
what the caller does with the result.
"""

from typing import TypeVar

from pydantic import BaseModel

from .openai_client import OpenAIClient

OutputModel = TypeVar("OutputModel", bound=BaseModel)

# Near zero so the same question gives the same structured answer.
DEFAULT_TEMPERATURE = 0.01


async def ask_model_for_structured_json(
    openai_client: OpenAIClient,
    model_name: str,
    system_prompt: str,
    user_content: str,
    output_model: type[OutputModel],
    previous_conversation_messages: list[dict[str, str]] | None = None,
) -> OutputModel:
    """Return a validated ``output_model`` instance built from the model's reply.

    ``previous_conversation_messages`` are earlier user and assistant messages, oldest first.

    Raises ``RuntimeError`` for an unfinished or empty reply, and Pydantic's
    ``ValidationError`` for bad JSON or mismatched fields. There are no retries
    and no fallback values.
    """
    # Step 1: order the messages as a transcript - instructions, history, current question.
    messages = [
        {"role": "system", "content": system_prompt},
        *(previous_conversation_messages or []),
        {"role": "user", "content": user_content},
    ]

    # Step 2: describe the exact JSON shape the model must return.
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": output_model.__name__,
            "schema": output_model.model_json_schema(),
            "strict": True,
        },
    }

    # Step 3: make one model call.
    model_reply = await openai_client.execute_chat_completion(
        messages,
        model=model_name,
        temperature=DEFAULT_TEMPERATURE,
        response_format=response_format,
    )

    # Step 4: reject a reply that was cut off or is empty.
    if model_reply.finish_reason != "stop":
        raise RuntimeError(f"{output_model.__name__} ended early: {model_reply.finish_reason}")
    if not model_reply.content:
        raise RuntimeError(f"{output_model.__name__} had no text; the model may have refused")

    # Step 5: parse the JSON and check every field.
    return output_model.model_validate_json(model_reply.content)
