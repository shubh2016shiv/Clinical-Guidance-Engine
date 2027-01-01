"""Settings for the search client."""

from dataclasses import dataclass, field


@dataclass
class MilvusSearchSettings:
    """Where Milvus is, which collection to search, and how."""

    # Where Milvus is and how to sign in.
    host: str = "localhost"
    port: int = 19530
    username: str = ""
    password: str = ""
    use_tls: bool = False
    timeout_seconds: int = 30

    # The collection (Milvus's word for a table).
    collection_name: str = "documents"
    # How many numbers each stored vector has. The embedder must produce the same.
    vector_dimension: int = 768
    # Load the collection into memory on connect, so the first search is not slow.
    load_collection_on_connect: bool = True

    # Field holding the vectors, and how Milvus compares them ("IP" = inner product).
    vector_field_name: str = "embedding"
    vector_similarity_metric: str = "IP"
    # Field used for keyword (BM25) matching in combined searches.
    keyword_field_name: str = "text_sparse"

    # How many results to return when a search does not say.
    default_max_results: int = 10
    # How hard the index looks for matches. Higher finds better matches but is slower.
    # Each index type has its own name for this setting: an HNSW index calls it "ef",
    # the IVF family calls it "nprobe", and FLAT and AUTOINDEX ignore it. Set the name
    # to match the index the collection was built with.
    index_search_param_name: str = "ef"
    index_search_depth: int = 64
    # Fields to return with each result.
    returned_field_names: list[str] = field(default_factory=list)
