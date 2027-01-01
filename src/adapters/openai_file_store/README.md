# OpenAI File Store

Manage OpenAI's hosted vector stores, which let a model search your documents.

## Reuse in another project

Copy the `openai_file_store` folder, install `openai`, and set `OPENAI_API_KEY`
(or pass `openai_api_key=`).

```python
from pathlib import Path

from openai_file_store import OpenAIFileStore

file_store = OpenAIFileStore()
try:
    vector_store = await file_store.create_vector_store("guidelines")
    await file_store.upload_files_and_wait_for_indexing(vector_store.id, [Path("guideline.pdf")])
    for store_file in await file_store.list_vector_store_files(vector_store.id):
        print((await file_store.get_uploaded_file_info(store_file.id)).filename, store_file.status)
finally:
    await file_store.close()
```

Indexing is given 600 seconds; change it with `indexing_timeout_seconds=`.

## Errors

All inherit from `FileStoreError`.

| Exception | Raised when |
| --- | --- |
| `FileStoreAuthenticationError` | The API key is missing or rejected |
| `FileStoreConnectionError` | OpenAI is unreachable |
| `FileStoreNotFoundError` | The store or file does not exist |
| `FileStoreRateLimitError` | Too many requests |
| `FileStoreLocalFileError` | A local file cannot be read |
| `FileStoreTimeoutError` | Indexing takes too long |

## Files

| File | Contents |
| --- | --- |
| [file_store_client.py](file_store_client.py) | `OpenAIFileStore` |
| [schema.py](schema.py) | `UploadedFileInfo` |
| [exceptions.py](exceptions.py) | Error types |

New to vector stores? Work through
[openai_file_store_walkthrough.ipynb](openai_file_store_walkthrough.ipynb), a step-by-step tutorial.
