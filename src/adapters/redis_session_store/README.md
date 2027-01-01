# Redis Session Store

Stores chat sessions and their messages in Redis.

In this repository the app connects to Redis at startup, but does not use `SessionStore` yet, so
chats are not saved.

## Reuse in another project

1. Copy the `redis_session_store` folder into your project.
2. Install `redis` and `aiobreaker`.
3. Pass your connection details in `RedisConfig`. The package reads no environment variables.

The examples assume the folder is importable as `redis_session_store`.

A runnable step-by-step guide is in [redis_session_store_walkthrough.ipynb](redis_session_store_walkthrough.ipynb).

## Quick start

```python
import asyncio

from redis_session_store import RedisConfig, RedisConnection, SessionStore


async def main() -> None:
    # 1. Connect.
    # 6381 is this package's default port. A standard Redis install uses 6379.
    # Add password="..." if your Redis asks for one.
    connection = RedisConnection(RedisConfig(host="localhost", port=6381))
    await connection.connect()
    store = SessionStore(connection)
    try:
        # 2. Start a chat.
        await store.save_session("s1", {"user": "alex"})
        # 3. Add messages and any new notes, such as OpenAI's last reply ID.
        await store.append_message("s1", {"role": "user", "content": "Hello"})
        await store.save_session("s1", {"last_response_id": "resp_123"})
        # 4. Read them back.
        print(await store.get_session("s1"))
        print(await store.get_messages("s1"))
        # 5. Remove the chat.
        await store.delete_session("s1")
    finally:
        await connection.close()


asyncio.run(main())
```

## Expiry

A chat is deleted when nothing has been written to it for `session_ttl` seconds (default 2 hours).
Every save and new message restarts the countdown for the whole chat. Reading does not.

![Redis TTL](Redis%20TTL.png)

## Errors

All inherit from `RedisStoreError`.

| Exception | Raised when |
| --- | --- |
| `RedisStoreConnectionError` | Redis is unreachable or not connected |
| `RedisStoreAuthenticationError` | The password is rejected |
| `RedisStoreOperationError` | A command fails, or the circuit breaker is open |
| `RedisStoreSerializationError` | A value cannot be converted to or from JSON |
| `RedisStoreTTLError` | An expiry is not a positive whole number |

## Files

| File | Contents |
| --- | --- |
| [connection.py](connection.py) | `RedisConnection`: connect, close, ping, retries, circuit breaker |
| [session_store.py](session_store.py) | `SessionStore`: sessions and messages |
| [settings.py](settings.py) | `RedisConfig` |
| [exceptions.py](exceptions.py) | Error types |
