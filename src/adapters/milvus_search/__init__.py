"""Search a Milvus collection by meaning, or by meaning and keyword together.

To reuse it, copy this folder into another project and install ``pymilvus``.
It imports nothing from the application around it. See README.md.
"""

from .exceptions import (
    MilvusSearchCollectionError,
    MilvusSearchConnectionError,
    MilvusSearchDimensionError,
    MilvusSearchError,
    MilvusSearchQueryError,
)
from .schema import SearchResult
from .search_client import MilvusSearchClient, TextEmbedder
from .settings import MilvusSearchSettings

__all__ = [
    "MilvusSearchClient",
    "MilvusSearchCollectionError",
    "MilvusSearchConnectionError",
    "MilvusSearchDimensionError",
    "MilvusSearchError",
    "MilvusSearchQueryError",
    "MilvusSearchSettings",
    "SearchResult",
    "TextEmbedder",
]
