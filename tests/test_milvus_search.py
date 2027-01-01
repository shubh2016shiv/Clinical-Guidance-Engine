"""Exercise the Milvus search adapter against a mocked Milvus client."""

import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from pymilvus import DataType

from src.adapters.milvus_search import (
    MilvusSearchClient,
    MilvusSearchCollectionError,
    MilvusSearchConnectionError,
    MilvusSearchDimensionError,
    MilvusSearchQueryError,
    MilvusSearchSettings,
)

MODULE = "src.adapters.milvus_search.search_client"


def make_embedder(dimension=3):
    embedder = MagicMock(dimensions=dimension)
    embedder.create_text_embedding = AsyncMock(return_value=[0.1] * dimension)
    embedder.close = AsyncMock()
    return embedder


def make_milvus(hits=(), *, stored_dimension=3):
    milvus = AsyncMock()
    milvus.has_collection.return_value = True
    milvus.describe_collection.return_value = {
        "fields": [
            {"name": "id", "type": DataType.INT64},
            {
                "name": "embedding",
                "type": DataType.FLOAT_VECTOR,
                "params": {"dim": stored_dimension},
            },
            {"name": "drug_name", "type": DataType.VARCHAR},
        ],
        "functions": [],
    }
    milvus.search.return_value = [list(hits)]
    milvus.hybrid_search.return_value = [list(hits)]
    milvus.query.return_value = [{"count(*)": 7}]
    return milvus


def make_client(milvus=None, embedder=None, **settings):
    search_settings = MilvusSearchSettings(
        vector_dimension=3, returned_field_names=["drug_name"], **settings
    )
    client = MilvusSearchClient(search_settings, embedder or make_embedder())
    client._milvus_connection = milvus or make_milvus()
    return client


def make_hit(hit_id, distance, **entity):
    return {"id": hit_id, "distance": distance, "entity": entity}


class ConnectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_connect_creates_a_single_client(self) -> None:
        milvus = make_milvus()

        async def slow_list_collections():
            await asyncio.sleep(0.01)

        milvus.list_collections.side_effect = slow_list_collections
        client = MilvusSearchClient(MilvusSearchSettings(vector_dimension=3), make_embedder())

        with patch(f"{MODULE}.AsyncMilvusClient", return_value=milvus) as client_class:
            await asyncio.gather(*(client.connect() for _ in range(4)))

        self.assertEqual(client_class.call_count, 1)
        milvus.load_collection.assert_awaited_once_with(collection_name="documents")

    async def test_unreachable_server_is_a_connection_error(self) -> None:
        milvus = make_milvus()
        milvus.list_collections.side_effect = RuntimeError("refused")
        client = MilvusSearchClient(MilvusSearchSettings(vector_dimension=3), make_embedder())

        with patch(f"{MODULE}.AsyncMilvusClient", return_value=milvus):
            with self.assertRaises(MilvusSearchConnectionError):
                await client.connect()

        milvus.close.assert_awaited_once()
        self.assertIsNone(client._milvus_connection)

    async def test_missing_collection_is_a_collection_error(self) -> None:
        milvus = make_milvus()
        milvus.has_collection.return_value = False
        client = MilvusSearchClient(MilvusSearchSettings(vector_dimension=3), make_embedder())

        with patch(f"{MODULE}.AsyncMilvusClient", return_value=milvus):
            with self.assertRaises(MilvusSearchCollectionError):
                await client.connect()

    async def test_close_releases_both_clients_and_refuses_further_work(self) -> None:
        milvus, embedder = make_milvus(), make_embedder()
        client = make_client(milvus, embedder)

        await client.close()
        await client.close()

        milvus.close.assert_awaited_once()
        embedder.close.assert_awaited_once()
        with self.assertRaises(MilvusSearchConnectionError):
            await client.connect()
        with self.assertRaises(MilvusSearchConnectionError):
            await client.search_by_meaning("metformin")
        embedder.create_text_embedding.assert_not_awaited()

    def test_embedder_of_the_wrong_size_is_rejected(self) -> None:
        with self.assertRaises(MilvusSearchDimensionError):
            MilvusSearchClient(MilvusSearchSettings(vector_dimension=3), make_embedder(5))


class CollectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_check_rejects_a_stored_vector_of_another_size(self) -> None:
        client = make_client(make_milvus(stored_dimension=5))

        with self.assertRaises(MilvusSearchDimensionError):
            await client.check_collection()

    async def test_count_records(self) -> None:
        self.assertEqual(await make_client().count_records(), 7)


class SearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_by_meaning_embeds_then_maps_the_hits(self) -> None:
        milvus = make_milvus([make_hit(7, 0.9, drug_name="metformin")])
        embedder = make_embedder()
        client = make_client(milvus, embedder)

        results = await client.search_by_meaning("diabetes", max_results=2)

        embedder.create_text_embedding.assert_awaited_once_with("diabetes")
        self.assertEqual((results[0].record_id, results[0].relevance_score), (7, 0.9))
        self.assertEqual(results[0].record_fields, {"drug_name": "metformin"})
        self.assertEqual(milvus.search.call_args.kwargs["limit"], 2)
        self.assertEqual(
            milvus.search.call_args.kwargs["search_params"],
            {"metric_type": "IP", "params": {"ef": 64}},
        )

    async def test_unknown_output_fields_are_dropped(self) -> None:
        milvus = make_milvus()
        client = make_client(milvus)
        client.settings.returned_field_names = ["drug_name", "id", "bogus"]

        await client.search_by_meaning("diabetes")

        self.assertEqual(milvus.search.call_args.kwargs["output_fields"], ["drug_name"])

    async def test_ef_is_raised_to_match_a_larger_limit(self) -> None:
        milvus = make_milvus()

        await make_client(milvus).search_by_meaning("diabetes", max_results=100)

        self.assertEqual(milvus.search.call_args.kwargs["search_params"]["params"], {"ef": 100})

    async def test_the_configured_metric_reaches_both_kinds_of_search(self) -> None:
        """A plain search used to send the index setting alone, ignoring the metric."""
        milvus = make_milvus()
        client = make_client(milvus, vector_similarity_metric="L2")

        await client.search_by_meaning("diabetes")
        await client.search_by_meaning_and_keyword("diabetes", "metformin")

        self.assertEqual(milvus.search.call_args.kwargs["search_params"]["metric_type"], "L2")
        meaning_request, _ = milvus.hybrid_search.call_args.kwargs["reqs"]
        self.assertEqual(meaning_request.param["metric_type"], "L2")

    async def test_an_ivf_index_is_told_nprobe_and_is_not_raised_to_the_limit(self) -> None:
        """Only HNSW refuses a search when its setting is below the result count."""
        milvus = make_milvus()
        client = make_client(milvus, index_search_param_name="nprobe", index_search_depth=16)

        await client.search_by_meaning("diabetes", max_results=100)

        self.assertEqual(milvus.search.call_args.kwargs["search_params"]["params"], {"nprobe": 16})

    async def test_milvus_and_embedding_failures_are_query_errors(self) -> None:
        milvus = make_milvus()
        milvus.search.side_effect = RuntimeError("boom")
        with self.assertRaises(MilvusSearchQueryError):
            await make_client(milvus).search_by_meaning("diabetes")

        embedder = make_embedder()
        embedder.create_text_embedding.side_effect = RuntimeError("api down")
        with self.assertRaises(MilvusSearchQueryError):
            await make_client(embedder=embedder).search_by_meaning("diabetes")

    async def test_combined_search_merges_a_vector_and_a_keyword_request(self) -> None:
        milvus = make_milvus([make_hit(7, 0.03, drug_name="Metformin")])
        client = make_client(milvus, keyword_field_name="drug_name_sparse")

        with patch(f"{MODULE}.RRFRanker") as ranker:
            results = await client.search_by_meaning_and_keyword(
                "Drug: metformin", "metformin", rrf_rank_constant=42
            )

        ranker.assert_called_once_with(42)
        kwargs = milvus.hybrid_search.call_args.kwargs
        dense, sparse = kwargs["reqs"]
        self.assertEqual((dense.anns_field, dense.data), ("embedding", [[0.1, 0.1, 0.1]]))
        self.assertEqual(dense.param, {"metric_type": "IP", "params": {"ef": 64}})
        self.assertEqual((sparse.anns_field, sparse.data), ("drug_name_sparse", ["metformin"]))
        self.assertEqual(sparse.param, {"metric_type": "BM25"})
        self.assertIs(kwargs["ranker"], ranker.return_value)
        self.assertEqual(kwargs["limit"], 10)
        self.assertEqual(results[0].record_fields, {"drug_name": "Metformin"})

    async def test_combined_search_fetches_more_candidates_than_the_limit(self) -> None:
        milvus = make_milvus()

        await make_client(milvus).search_by_meaning_and_keyword("q", "metformin", max_results=40)

        dense, sparse = milvus.hybrid_search.call_args.kwargs["reqs"]
        self.assertEqual((dense.limit, sparse.limit), (120, 120))
        self.assertEqual(dense.param["params"], {"ef": 120})


if __name__ == "__main__":
    unittest.main()
