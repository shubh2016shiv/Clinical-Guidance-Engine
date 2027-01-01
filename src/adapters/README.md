# External adapters

This package owns code that communicates with external services. Agent decisions,
tool selection, citation formatting, and medical response policy belong outside it.

| Package | Current implementation | Contract |
| --- | --- | --- |
| `llm_provider` | `openai_client.py` calls the Chat Completions and Responses APIs; `embeddings.py` creates the query embeddings used for vector search. | Self-contained and reusable; `exceptions.py` holds its errors. |
| `vector_store` | `milvus_vector_store.py`, `openai_vector_store.py` | `base.py` applies to Milvus vector search; `OpenAIVectorStoreClient` handles OpenAI hosted vector stores and files. |
| `redis_session_store` | `connection.py` owns the Redis client; `session_store.py` stores sessions and messages. | Self-contained and reusable; `exceptions.py` holds its errors. |

The app creates its Redis connection with `redis_client_factory.py`.

Application code creates the client with `openai_client_factory.py`, which passes the app's
settings to the adapter.
