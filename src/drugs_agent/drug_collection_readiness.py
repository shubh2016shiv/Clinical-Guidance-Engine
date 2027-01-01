"""Confirm the drug collection exists and holds data before the agent uses it."""

from pymilvus import FunctionType

from src.adapters.milvus_search import MilvusSearchClient, MilvusSearchCollectionError


async def verify_drug_collection_ready_for_search(milvus_client: MilvusSearchClient) -> int:
    """Return the drug record count, raising if the collection cannot support search."""
    await milvus_client.connect()
    await milvus_client.check_collection()
    await _require_drug_name_bm25_function(milvus_client)
    drug_record_count = await milvus_client.count_records()
    if drug_record_count == 0:
        raise MilvusSearchCollectionError(
            f"Collection '{milvus_client.collection_name}' is empty. "
            "Run drug_data_ingestion_pipeline/drug_ingestion_pipeline.py first."
        )
    return drug_record_count


async def _require_drug_name_bm25_function(milvus_client: MilvusSearchClient) -> None:
    keyword_field_name = milvus_client.settings.keyword_field_name
    drug_collection_schema = await milvus_client.load_and_describe_collection()
    has_drug_name_bm25_function = any(
        collection_function["type"] == FunctionType.BM25
        and keyword_field_name in collection_function["output_field_names"]
        for collection_function in drug_collection_schema["functions"]
    )
    if not has_drug_name_bm25_function:
        raise MilvusSearchCollectionError(
            f"Collection '{milvus_client.collection_name}' has no BM25 field '{keyword_field_name}', "
            "so it was built before hybrid search. Re-run the ingestion pipeline "
            "with drop_existing: true."
        )
