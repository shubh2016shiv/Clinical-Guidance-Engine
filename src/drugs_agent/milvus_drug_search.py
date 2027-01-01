"""Search Milvus drug records by meaning and, when a name is given, by the name too."""

from src.adapters.milvus_search import MilvusSearchClient, SearchResult


def build_drug_embedding_query_text(drug_name: str | None, drug_class: str | None) -> str:
    """Format search text like the drug records used to build the index."""
    labeled_query_parts = []
    if drug_name and drug_name.strip():
        labeled_query_parts.append(f"Drug: {drug_name.strip()}")
    if drug_class and drug_class.strip():
        labeled_query_parts.append(f"Class: {drug_class.strip()}")
    if not labeled_query_parts:
        raise ValueError("Give a drug_name, a drug_class, or both")
    return " | ".join(labeled_query_parts)


class DrugSearcher:
    """Find drugs by meaning and, for drug names, by exact words as well.

    A combined search scores results by rank position, so its scores should not
    be compared with meaning-only scores or used as similarity thresholds.
    """

    def __init__(self, milvus_client: MilvusSearchClient, *, rrf_rank_constant: int = 60) -> None:
        self.milvus_client = milvus_client
        self.rrf_rank_constant = rrf_rank_constant

    async def search_drug_records(
        self,
        drug_name: str | None = None,
        drug_class: str | None = None,
        max_drug_results: int | None = None,
    ) -> list[SearchResult]:
        query_text = build_drug_embedding_query_text(drug_name, drug_class)

        # A class has no exact name to match, so meaning alone is searched.
        if not (drug_name and drug_name.strip()):
            return await self.milvus_client.search_by_meaning(
                query_text, max_results=max_drug_results
            )

        return await self.milvus_client.search_by_meaning_and_keyword(
            query_text,
            drug_name.strip(),
            max_results=max_drug_results,
            rrf_rank_constant=self.rrf_rank_constant,
        )
