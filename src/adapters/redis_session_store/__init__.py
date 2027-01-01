"""A small, self-contained Redis store for chat sessions.

To reuse it, copy this folder into another project and install ``redis`` and
``aiobreaker``. It imports nothing from the application around it. See README.md.
"""

from .connection import RedisConnection
from .exceptions import (
    RedisStoreAuthenticationError,
    RedisStoreConnectionError,
    RedisStoreError,
    RedisStoreOperationError,
    RedisStoreSerializationError,
    RedisStoreTTLError,
)
from .session_store import SessionStore
from .settings import RedisConfig

__all__ = [
    "RedisConfig",
    "RedisConnection",
    "RedisStoreAuthenticationError",
    "RedisStoreConnectionError",
    "RedisStoreError",
    "RedisStoreOperationError",
    "RedisStoreSerializationError",
    "RedisStoreTTLError",
    "SessionStore",
]
