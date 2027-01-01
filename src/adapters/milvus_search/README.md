# Milvus Search

Search a Milvus collection by meaning, or by meaning and keyword together. It reads
data only; loading data into Milvus is done elsewhere.

## Reuse in another project

1. Copy the `milvus_search` folder into your project.
2. Install `pymilvus`.
3. Provide an embedder: an object with `dimensions`, `create_text_embedding(text)` and `close()`.
   `llm_provider.OpenAITextEmbeddingClient` is one.

```python
from milvus_search import MilvusSearchClient, MilvusSearchSettings

search_settings = MilvusSearchSettings(
    collection_name="documents",
    vector_dimension=768,
    keyword_field_name="title_sparse",  # a BM25 field, for combined search
    returned_field_names=["title", "text"],
)
search_client = MilvusSearchClient(search_settings, text_embedder)
await search_client.connect()
try:
    await search_client.check_collection()
    search_results = await search_client.search_by_meaning(
        "medicine for high blood sugar", max_results=5
    )
    search_results = await search_client.search_by_meaning_and_keyword("diabetes drug", "metformin")
finally:
    await search_client.close()  # also closes the embedder
```

## Errors

All inherit from `MilvusSearchError`.

| Exception | Raised when |
| --- | --- |
| `MilvusSearchConnectionError` | Milvus is unreachable, or the client is closed |
| `MilvusSearchCollectionError` | The collection is missing or cannot be used |
| `MilvusSearchDimensionError` | Vector sizes do not match |
| `MilvusSearchQueryError` | A search, or turning text into a vector, fails |

## Files

| File | Contents |
| --- | --- |
| [search_client.py](search_client.py) | `MilvusSearchClient` |
| [settings.py](settings.py) | `MilvusSearchSettings` |
| [schema.py](schema.py) | `SearchResult` |
| [exceptions.py](exceptions.py) | Error types |

New to Milvus? Work through
[milvus_search_walkthrough.ipynb](milvus_search_walkthrough.ipynb), a step-by-step tutorial.
