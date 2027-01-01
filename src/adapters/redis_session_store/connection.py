"""Own the Redis client, and run commands safely.

Every command goes through ``run``, which:
1. Lets the Redis client retry a failed command with growing delays.
2. Stops sending commands for a while after repeated failures (circuit breaker).
3. Translates failures into this package's errors.
"""

import logging
from collections.abc import Awaitable, Callable
from datetime import timedelta
from typing import TypeVar

import redis.asyncio as aioredis
from aiobreaker import CircuitBreaker, CircuitBreakerError
from redis.asyncio.retry import Retry
from redis.backoff import ExponentialBackoff
from redis.exceptions import AuthenticationError
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from .exceptions import (
    RedisStoreAuthenticationError,
    RedisStoreConnectionError,
    RedisStoreError,
    RedisStoreOperationError,
    RedisStoreSerializationError,
)
from .settings import RedisConfig

logger = logging.getLogger(__name__)

Result = TypeVar("Result")


class RedisConnection:
    """One connection pool, with retries and a circuit breaker."""

    def __init__(self, config: RedisConfig) -> None:
        self.config = config
        # Created by connect().
        self._client: aioredis.Redis | None = None

        # Step 1: how often, and how patiently, to retry one command.
        self.retry_policy = Retry(
            backoff=ExponentialBackoff(base=config.retry_base_delay, cap=config.retry_max_delay),
            retries=config.retry_attempts,
        )

        # Step 2: when to stop trying altogether. Bad data does not count as
        # a failure, because it says nothing about the health of Redis.
        self._circuit_breaker = CircuitBreaker(
            fail_max=config.circuit_breaker_fail_max,
            timeout_duration=timedelta(seconds=config.circuit_breaker_timeout),
        )
        self._circuit_breaker.add_excluded_exceptions(
            RedisStoreSerializationError, ValueError, TypeError
        )

    @property
    def client(self) -> aioredis.Redis:
        """The connected client. Raises if ``connect()`` has not succeeded."""
        if self._client is None:
            raise RedisStoreConnectionError("Redis is not connected. Call connect() first.")
        return self._client

    async def connect(self) -> None:
        """Open the connection and confirm Redis answers."""
        # Step 1: release any earlier connection.
        await self.close()

        # Step 2: build the client. This does not contact Redis yet.
        config = self.config
        client = aioredis.Redis(
            host=config.host,
            port=config.port,
            db=config.db,
            password=config.password,
            ssl=config.ssl,
            max_connections=config.max_connections,
            socket_timeout=config.socket_timeout,
            socket_connect_timeout=config.socket_connect_timeout,
            decode_responses=True,
            retry=self.retry_policy,
        )

        # Step 3: PING, and release the client if that fails for any reason.
        try:
            await self._circuit_breaker.call_async(client.ping)
        except AuthenticationError as exc:
            await client.aclose()
            raise RedisStoreAuthenticationError(f"Redis authentication failed: {exc}") from exc
        except (RedisConnectionError, RedisTimeoutError, CircuitBreakerError, OSError) as exc:
            await client.aclose()
            raise RedisStoreConnectionError(f"Could not connect to Redis: {exc}") from exc
        except Exception:
            await client.aclose()
            raise

        # Step 4: keep the client only once it is known to work.
        self._client = client
        logger.info("Connected to Redis at %s:%s", config.host, config.port)

    async def close(self) -> None:
        """Release the connection. Safe to call when not connected."""
        if self._client is None:
            return
        try:
            await self._client.aclose()
        except Exception:
            # Shutdown should carry on even if closing fails.
            logger.error("Error while closing the Redis connection", exc_info=True)
        finally:
            self._client = None

    async def ping(self) -> bool:
        """Return whether Redis answers right now."""
        if self._client is None:
            return False
        try:
            return await self._client.ping() is True
        except Exception as exc:
            logger.warning("Redis ping failed: %s", exc)
            return False

    async def run(self, operation: str, command: Callable[[], Awaitable[Result]]) -> Result:
        """Run ``command`` and translate any failure.

        ``operation`` describes the action and appears in error messages.
        """
        try:
            return await self._circuit_breaker.call_async(command)
        except RedisStoreError:
            raise
        except (TypeError, ValueError) as exc:
            raise RedisStoreSerializationError(f"Failed to {operation}: {exc}") from exc
        except CircuitBreakerError as exc:
            raise RedisStoreOperationError(f"Failed to {operation}: circuit is open") from exc
        except Exception as exc:
            logger.error("Failed to %s", operation, exc_info=True)
            raise RedisStoreOperationError(f"Failed to {operation}: {exc}") from exc
