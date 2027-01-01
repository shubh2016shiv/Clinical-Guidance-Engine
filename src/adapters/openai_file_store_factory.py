"""Create the OpenAI file store client from this application's settings."""

from src.config import get_settings

from .openai_file_store import OpenAIFileStore


def create_openai_file_store() -> OpenAIFileStore:
    """Return a file store client using the app's OpenAI key."""
    return OpenAIFileStore(get_settings().openai_api_key)
