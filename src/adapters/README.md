# Adapters

An **adapter** is the code that talks to one outside service, such as OpenAI or a database. The
rest of the app calls the adapter instead of the service, so the details stay in one place.

Decisions about what the agent does or says do not belong here.

## The four adapters

| Folder | Talks to | What it does | Main class |
| --- | --- | --- | --- |
| [llm_provider](llm_provider/README.md) | OpenAI models | Gets replies from a model, and turns text into vectors (embeddings) | `OpenAIClient`, `OpenAITextEmbeddingClient` |
| [milvus_search](milvus_search/README.md) | Milvus | Searches the drug records | `MilvusSearchClient` |
| [openai_file_store](openai_file_store/README.md) | OpenAI file storage | Holds the guideline documents a model searches | `OpenAIFileStore` |
| [redis_session_store](redis_session_store/README.md) | Redis | Saves chat sessions | `RedisConnection`, `SessionStore` |

**Redis is only partly in use.** The app connects to Redis at startup, but nothing calls
`SessionStore` yet, so chats are not saved there.

## How the app creates them

The four folders know nothing about this app, so they can be copied into another project. A
**factory** is a small function that reads the app's settings (from `src.config`) and builds the
object for you. In app code, use the factory instead of building the object yourself.

| Factory | Gives you | Used by |
| --- | --- | --- |
| `create_openai_client()` in [openai_client_factory.py](openai_client_factory.py) | `OpenAIClient` | web app, clinical guideline agent, `src/app.py` |
| `create_milvus_search_client()` in [milvus_client_factory.py](milvus_client_factory.py) | `MilvusSearchClient`, with its embedding client | web app, startup checks |
| `create_openai_file_store()` in [openai_file_store_factory.py](openai_file_store_factory.py) | `OpenAIFileStore` | clinical guideline agent |
| `create_redis_connection()` in [redis_client_factory.py](redis_client_factory.py) | `RedisConnection` | startup checks |

## Where to start reading

1. The README of the adapter you need.
2. Its `..._walkthrough.ipynb` notebook, which explains it step by step.
3. Its code. Each folder keeps its error types in `exceptions.py`.
