"""Search one Milvus collection.

A vector is a list of numbers that stands for the meaning of a text. Texts with
similar meanings have similar vectors, so searching vectors finds records by
meaning even when the words differ. Keyword search (BM25) matches the words
themselves, which is better for exact names.

Use the methods in this order:

    connect                          open the connection
    check_collection                 make sure the collection can be searched
    count_records                    see how much data it holds
    search_by_meaning                find records with a similar meaning
    search_by_meaning_and_keyword    combine that with an exact word match
    close                            release the connection
"""

import asyncio
import logging
from typing import Any, Protocol

from pymilvus import AnnSearchRequest, AsyncMilvusClient, DataType, RRFRanker

from .exceptions import (
    MilvusSearchCollectionError,
    MilvusSearchConnectionError,
    MilvusSearchDimensionError,
    MilvusSearchError,
    MilvusSearchQueryError,
)
from .schema import SearchResult
from .settings import MilvusSearchSettings

logger = logging.getLogger(__name__)

# A combined search asks each side for more results than needed, so that a
# record ranked moderately by both can still reach the final list.
CANDIDATES_PER_REQUESTED_RESULT = 3
MIN_CANDIDATES_PER_SEARCH = 30


class TextEmbedder(Protocol):
    """Anything that turns text into a vector, such as an OpenAI embedding client."""

    dimensions: int

    async def create_text_embedding(self, input_text: str) -> list[float]: ...

    async def close(self) -> None: ...


class MilvusSearchClient:
    """Search a collection using text. Create one and share it."""

    def __init__(self, settings: MilvusSearchSettings, text_embedder: TextEmbedder) -> None:
        """``text_embedder`` is closed by ``close()``, so give each client its own."""
        # A different vector size would make every search fail later, so fail now.
        if text_embedder.dimensions != settings.vector_dimension:
            raise MilvusSearchDimensionError(
                f"Embedder makes vectors of size {text_embedder.dimensions}, "
                f"but the collection is set to {settings.vector_dimension}."
            )
        self.settings = settings
        self._text_embedder = text_embedder
        self._milvus_connection: AsyncMilvusClient | None = None
        # Filled the first time the collection is used, then reused.
        self._collection_description: dict[str, Any] | None = None
        self._is_closed = False
        # Stops two requests arriving together from each opening a connection.
        self._connect_lock = asyncio.Lock()

    @property
    def collection_name(self) -> str:
        return self.settings.collection_name

    # ------------------------------------------------------------------
    # Open and close
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """Connect to Milvus. Safe to call more than once."""
        if self._is_closed:
            raise MilvusSearchConnectionError("This client is closed. Create a new one.")
        async with self._connect_lock:
            if self._milvus_connection is not None:
                return
            await self._open_connection()
        if self.settings.load_collection_on_connect:
            await self.load_and_describe_collection()

    async def _open_connection(self) -> None:
        settings = self.settings
        url_scheme = "https" if settings.use_tls else "http"
        milvus_connection = None
        try:
            milvus_connection = AsyncMilvusClient(
                uri=f"{url_scheme}://{settings.host}:{settings.port}",
                user=settings.username,
                password=settings.password,
                timeout=settings.timeout_seconds,
            )
            # Creating the client proves little, so ask Milvus a question.
            await milvus_connection.list_collections()
        except Exception as exc:
            if milvus_connection is not None:
                await milvus_connection.close()
            raise MilvusSearchConnectionError(
                f"Could not connect to Milvus at {settings.host}:{settings.port}: {exc}"
            ) from exc
        self._milvus_connection = milvus_connection

    async def close(self) -> None:
        """Close the connection and the embedder. The client cannot be used again."""
        if self._is_closed:
            return
        self._is_closed = True
        milvus_connection, self._milvus_connection = self._milvus_connection, None
        try:
            if milvus_connection is not None:
                await milvus_connection.close()
        except Exception as exc:
            raise MilvusSearchConnectionError(f"Could not close Milvus: {exc}") from exc
        finally:
            await self._text_embedder.close()

    async def _get_milvus_connection(self) -> AsyncMilvusClient:
        await self.connect()
        assert self._milvus_connection is not None  # connect() either sets it or raises
        return self._milvus_connection

    # ------------------------------------------------------------------
    # Check the collection
    # ------------------------------------------------------------------

    async def load_and_describe_collection(self) -> dict[str, Any]:
        """Load the collection and return its fields and functions."""
        if self._collection_description is not None:
            return self._collection_description
        milvus_connection = await self._get_milvus_connection()
        collection_name = self.collection_name
        try:
            if not await milvus_connection.has_collection(collection_name=collection_name):
                raise MilvusSearchCollectionError(
                    f"Collection '{collection_name}' does not exist in Milvus. Load your data first."
                )
            collection_description = await milvus_connection.describe_collection(
                collection_name=collection_name
            )
            # Milvus can only search a collection that is loaded into memory.
            await milvus_connection.load_collection(collection_name=collection_name)
        except MilvusSearchError:
            raise
        except Exception as exc:
            raise MilvusSearchCollectionError(
                f"Failed to load collection '{collection_name}': {exc}"
            ) from exc
        self._collection_description = collection_description
        return collection_description

    async def check_collection(self) -> None:
        """Check that the collection loads and stores vectors of the expected size."""
        collection_description = await self.load_and_describe_collection()
        settings = self.settings
        matching_vector_fields = [
            field
            for field in collection_description["fields"]
            if field["name"] == settings.vector_field_name
            and field["type"] == DataType.FLOAT_VECTOR
        ]
        if not matching_vector_fields:
            raise MilvusSearchCollectionError(
                f"Collection '{self.collection_name}' has no vector field "
                f"'{settings.vector_field_name}'"
            )
        stored_vector_dimension = int(matching_vector_fields[0]["params"]["dim"])
        if stored_vector_dimension != settings.vector_dimension:
            raise MilvusSearchDimensionError(
                f"Collection '{self.collection_name}' stores vectors of size "
                f"{stored_vector_dimension}; expected {settings.vector_dimension}. "
                "Check how the data was loaded."
            )

    async def count_records(self) -> int:
        """Return how many records the collection holds."""
        await self.load_and_describe_collection()
        milvus_connection = await self._get_milvus_connection()
        try:
            count_rows = await milvus_connection.query(
                collection_name=self.collection_name, filter="", output_fields=["count(*)"]
            )
            return int(count_rows[0]["count(*)"])
        except Exception as exc:
            raise MilvusSearchCollectionError(
                f"Could not count records in '{self.collection_name}': {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    async def search_by_meaning(
        self, query_text: str, max_results: int | None = None
    ) -> list[SearchResult]:
        """Return the records whose meaning is closest to ``query_text``."""
        max_results = max_results or self.settings.default_max_results
        query_vector = await self._create_query_vector(query_text)
        returned_field_names = await self._find_returned_field_names()
        milvus_connection = await self._get_milvus_connection()
        try:
            milvus_hits = await milvus_connection.search(
                collection_name=self.collection_name,
                data=[query_vector],  # Milvus accepts several queries at once; we send one
                anns_field=self.settings.vector_field_name,
                search_params=self._build_search_params(max_results),
                limit=max_results,
                output_fields=returned_field_names,
            )
        except Exception as exc:
            raise MilvusSearchQueryError(f"Milvus search failed: {exc}") from exc
        return self._convert_hits_to_results(milvus_hits, returned_field_names)

    async def search_by_meaning_and_keyword(
        self,
        query_text: str,
        query_keyword: str,
        max_results: int | None = None,
        *,
        # Used to merge the two result lists (RRF, "reciprocal rank fusion"). A record
        # earns 1 / (rrf_rank_constant + its position) from each list it appears in,
        # and the totals decide the final order. With 60, first place earns 1/61 and
        # tenth 1/70: nearly equal, so a record found by both searches usually beats one
        # that tops only one. A smaller number rewards top positions more. 60 is the usual value.
        rrf_rank_constant: int = 60,
    ) -> list[SearchResult]:
        """Combine a meaning search for ``query_text`` with a word match for ``query_keyword``.

        The two produce scores on different scales, so they are merged by rank
        position (called RRF). ``rrf_rank_constant`` controls how much the top
        positions count: a smaller number favours them more.
        """
        max_results = max_results or self.settings.default_max_results
        candidate_count = max(
            max_results * CANDIDATES_PER_REQUESTED_RESULT, MIN_CANDIDATES_PER_SEARCH
        )
        query_vector = await self._create_query_vector(query_text)
        returned_field_names = await self._find_returned_field_names()
        milvus_connection = await self._get_milvus_connection()

        # Step 1: describe the two searches.
        meaning_search_request = AnnSearchRequest(
            data=[query_vector],
            anns_field=self.settings.vector_field_name,
            param=self._build_search_params(candidate_count),
            limit=candidate_count,
        )
        keyword_search_request = AnnSearchRequest(
            data=[query_keyword],
            anns_field=self.settings.keyword_field_name,
            param={"metric_type": "BM25"},
            limit=candidate_count,
        )

        # Step 2: let Milvus run both and merge them.
        try:
            milvus_hits = await milvus_connection.hybrid_search(
                collection_name=self.collection_name,
                reqs=[meaning_search_request, keyword_search_request],
                ranker=RRFRanker(rrf_rank_constant),
                limit=max_results,
                output_fields=returned_field_names,
            )
        except Exception as exc:
            raise MilvusSearchQueryError(f"Milvus combined search failed: {exc}") from exc
        return self._convert_hits_to_results(milvus_hits, returned_field_names)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _create_query_vector(self, query_text: str) -> list[float]:
        if self._is_closed:
            raise MilvusSearchConnectionError("This client is closed. Create a new one.")
        try:
            query_vector = await self._text_embedder.create_text_embedding(query_text)
        except Exception as exc:
            raise MilvusSearchQueryError(f"Could not turn the text into a vector: {exc}") from exc
        if len(query_vector) != self.settings.vector_dimension:
            raise MilvusSearchDimensionError(
                f"Vector has size {len(query_vector)}; expected {self.settings.vector_dimension}."
            )
        return query_vector

    def _build_search_params(self, result_count: int) -> dict[str, Any]:
        """How Milvus should compare vectors, and how hard the index should look."""
        settings = self.settings
        search_depth = settings.index_search_depth
        if settings.index_search_param_name == "ef":
            # An HNSW index refuses a search when ef is below the number of
            # results asked for, so raise it to match.
            search_depth = max(search_depth, result_count)
        return {
            "metric_type": settings.vector_similarity_metric,
            "params": {settings.index_search_param_name: search_depth},
        }

    async def _find_returned_field_names(self) -> list[str]:
        """The configured fields that exist. A typo is reported, not fatal."""
        collection_description = await self.load_and_describe_collection()
        existing_field_names = {field["name"] for field in collection_description["fields"]}
        # The vector and the key are never returned as ordinary data.
        existing_field_names -= {self.settings.vector_field_name, "id"}
        requested_field_names = self.settings.returned_field_names
        returned_field_names = [
            field_name for field_name in requested_field_names if field_name in existing_field_names
        ]
        if len(returned_field_names) < len(requested_field_names):
            logger.warning(
                "Ignoring unknown returned fields: %s",
                sorted(set(requested_field_names) - existing_field_names),
            )
        return returned_field_names

    def _convert_hits_to_results(
        self, milvus_hits: Any, returned_field_names: list[str]
    ) -> list[SearchResult]:
        # Milvus returns one list per query; we sent one query.
        search_results = [
            SearchResult(
                record_id=hit["id"],
                relevance_score=float(hit["distance"]),
                record_fields={
                    field_name: hit["entity"].get(field_name) for field_name in returned_field_names
                },
            )
            for hit in (milvus_hits[0] if milvus_hits else [])
        ]
        logger.info("Search returned %d results", len(search_results))
        return search_results
