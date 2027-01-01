# OpenAI File Store

Manage OpenAI's hosted vector stores, which let a model search your documents.

## Reuse in another project

Copy the `openai_file_store` folder, install `openai`, and set `OPENAI_API_KEY`
(or pass `api_key=`).

```python
from pathlib import Path

from openai_file_store import OpenAIFileStore

files = OpenAIFileStore()
try:
    store = await files.create_store("guidelines")
    await files.upload_files_and_wait(store.id, [Path("guideline.pdf")])
    for record in await files.list_files(store.id):
        print((await files.get_file_info(record.id)).filename, record.status)
finally:
    await files.close()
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
| [client.py](client.py) | `OpenAIFileStore` |
| [schema.py](schema.py) | `UploadedFileInfo` |
| [exceptions.py](exceptions.py) | Error types |

New to vector stores? Work through
[openai_file_store_walkthrough.ipynb](openai_file_store_walkthrough.ipynb), a step-by-step tutorial.
