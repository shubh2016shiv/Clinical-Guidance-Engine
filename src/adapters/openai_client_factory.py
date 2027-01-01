"""Create the OpenAI client from this application's settings.

``llm_provider`` is reusable and knows nothing about this app. This file is the
one place where the app's settings are handed to it.
"""

from src.config import get_settings

from .llm_provider import LLMConfig, OpenAIClient


def create_openai_client(model_name: str | None = None) -> OpenAIClient:
    """Return a client configured from the app's OpenAI settings."""
    # Step 1: read the settings, which also cover values from the .env file.
    settings = get_settings()
    # Step 2: turn them into the adapter's own settings object.
    config = LLMConfig(
        model_name=model_name or settings.openai_model_name,
        temperature=settings.openai_temperature,
        top_p=settings.openai_top_p,
        max_output_tokens=settings.openai_max_output_tokens,
    )
    # Step 3: create the client with the app's key.
    return OpenAIClient(config, api_key=settings.openai_api_key)
