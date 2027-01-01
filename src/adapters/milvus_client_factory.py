"""Create the Milvus search client from this application's app_settings.

``milvus_search`` and ``llm_provider`` are reusable and know nothing about this
app. This file is the one place where the two are joined to the app's app_settings.
"""

from src.config import get_settings

from .llm_provider import OpenAITextEmbeddingClient
from .milvus_search import MilvusSearchClient, MilvusSearchSettings

# The drug collection's keyword column, as created by the ingestion pipeline.
DRUG_NAME_KEYWORD_FIELD_NAME = "drug_name_sparse"


def create_milvus_search_client() -> MilvusSearchClient:
    """Return an unconnected client for the drug collection."""
    app_settings = get_settings()
    search_settings = MilvusSearchSettings(
        host=app_settings.milvus_host,
        port=app_settings.milvus_port,
        username=app_settings.milvus_user,
        password=app_settings.milvus_password,
        use_tls=app_settings.milvus_secure,
        timeout_seconds=app_settings.milvus_timeout,
        collection_name=app_settings.milvus_collection_name,
        vector_dimension=app_settings.milvus_embedding_dimension,
        load_collection_on_connect=app_settings.milvus_load_on_startup,
        keyword_field_name=DRUG_NAME_KEYWORD_FIELD_NAME,
        default_max_results=app_settings.milvus_search_top_k,
        index_search_depth=app_settings.milvus_search_ef,
        returned_field_names=app_settings.milvus_search_output_fields,
    )
    text_embedder = OpenAITextEmbeddingClient(
        app_settings.openai_embedding_model,
        app_settings.milvus_embedding_dimension,
        api_key=app_settings.openai_api_key,
    )
    return MilvusSearchClient(search_settings, text_embedder)
