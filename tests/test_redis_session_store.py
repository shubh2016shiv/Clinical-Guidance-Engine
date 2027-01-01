"""Exercise the Redis session store against a mocked Redis client."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call, patch

from redis.exceptions import ConnectionError as RedisConnectionError

from src.adapters.redis_client_factory import create_redis_connection
from src.adapters.redis_session_store import (
    RedisConfig,
    RedisConnection,
    RedisStoreConnectionError,
    RedisStoreOperationError,
    RedisStoreSerializationError,
    RedisStoreTTLError,
    SessionStore,
)

REDIS = "src.adapters.redis_session_store.connection.aioredis.Redis"


def make_store(pipeline_results=None):
    connection = RedisConnection(RedisConfig(key_prefix="test"))
    client = AsyncMock()
    pipe = MagicMock()
    pipe.__aenter__ = AsyncMock(return_value=pipe)
    pipe.__aexit__ = AsyncMock(return_value=False)
    pipe.execute = AsyncMock(return_value=pipeline_results or [])
    client.pipeline = MagicMock(return_value=pipe)
    connection._client = client
    return SessionStore(connection), client, pipe


class RedisConnectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_connect_passes_ssl_and_retry_to_client(self) -> None:
        connection = RedisConnection(RedisConfig(ssl=True))
        client = AsyncMock()
        with patch(REDIS, return_value=client) as redis_cls:
            await connection.connect()

        self.assertTrue(redis_cls.call_args.kwargs["ssl"])
        self.assertIs(redis_cls.call_args.kwargs["retry"], connection.retry_policy)
        self.assertIs(connection.client, client)

    async def test_reconnect_closes_previous_client(self) -> None:
        connection = RedisConnection(RedisConfig())
        previous_client, new_client = AsyncMock(), AsyncMock()
        with patch(REDIS, side_effect=[previous_client, new_client]):
            await connection.connect()
            await connection.connect()

        previous_client.aclose.assert_awaited_once()
        self.assertIs(connection.client, new_client)

    async def test_failed_connect_closes_new_client(self) -> None:
        connection = RedisConnection(RedisConfig())
        client = AsyncMock()
        client.ping.side_effect = RedisConnectionError("refused")
        with patch(REDIS, return_value=client):
            with self.assertRaises(RedisStoreConnectionError):
                await connection.connect()

        client.aclose.assert_awaited_once()
        with self.assertRaises(RedisStoreConnectionError):
            _ = connection.client

    def test_factory_passes_app_settings(self) -> None:
        settings = SimpleNamespace(
            redis_host="redis.internal",
            redis_port=6380,
            redis_db=2,
            redis_password="secret",
            redis_ssl=True,
            redis_max_connections=10,
            redis_socket_timeout=3,
            redis_socket_connect_timeout=4,
            redis_retry_max_attempts=1,
            redis_retry_base_delay=0.2,
            redis_retry_max_delay=1.0,
            redis_circuit_breaker_fail_max=7,
            redis_circuit_breaker_timeout=9,
            redis_key_prefix="app",
            redis_default_session_ttl=100,
        )
        with patch("src.adapters.redis_client_factory.get_settings", return_value=settings):
            config = create_redis_connection().config

        self.assertEqual((config.host, config.port, config.db), ("redis.internal", 6380, 2))
        self.assertEqual((config.key_prefix, config.session_ttl), ("app", 100))
        self.assertEqual((config.retry_attempts, config.circuit_breaker_fail_max), (1, 7))


class SessionStoreTests(unittest.IsolatedAsyncioTestCase):
    BOTH_EXPIRIES = [call("test:session:s1", 7200), call("test:history:s1:messages", 7200)]

    async def test_saving_notes_restarts_the_whole_chat_expiry(self) -> None:
        store, _, pipe = make_store()

        await store.save_session("s1", {"user": "a"})

        pipe.hset.assert_called_once_with("test:session:s1", mapping={"user": '"a"'})
        self.assertEqual(pipe.expire.call_args_list, self.BOTH_EXPIRIES)
        pipe.execute.assert_awaited_once()

    async def test_appending_a_message_trims_and_restarts_the_whole_chat_expiry(self) -> None:
        store, _, pipe = make_store()

        await store.append_message("s1", {"role": "user", "content": "hi"})

        self.assertEqual(pipe.lpush.call_args.args[0], "test:history:s1:messages")
        pipe.ltrim.assert_called_once_with("test:history:s1:messages", 0, 19)
        self.assertEqual(pipe.expire.call_args_list, self.BOTH_EXPIRIES)
        pipe.execute.assert_awaited_once()

    async def test_notes_are_decoded_and_missing_chat_is_none(self) -> None:
        store, client, _ = make_store()
        client.hgetall.side_effect = [{"visits": "2", "note": "plain text"}, {}]

        self.assertEqual(await store.get_session("s1"), {"visits": 2, "note": "plain text"})
        self.assertIsNone(await store.get_session("s1"))

    async def test_delete_removes_both_keys(self) -> None:
        store, client, _ = make_store()
        client.delete.return_value = 2

        self.assertTrue(await store.delete_session("s1"))

        client.delete.assert_awaited_once_with("test:session:s1", "test:history:s1:messages")

    async def test_messages_are_returned_oldest_first(self) -> None:
        store, client, _ = make_store()
        client.lrange.return_value = ['{"content": "second"}', '{"content": "first"}']

        messages = await store.get_messages("s1")

        self.assertEqual([m["content"] for m in messages], ["first", "second"])

    async def test_redis_failure_maps_to_operation_error(self) -> None:
        store, client, _ = make_store()
        client.lrange.side_effect = RedisConnectionError("down")
        with self.assertRaises(RedisStoreOperationError):
            await store.get_messages("s1")

    async def test_unserializable_message_maps_to_serialization_error(self) -> None:
        store, _, pipe = make_store()
        with self.assertRaises(RedisStoreSerializationError):
            await store.append_message("s1", {"content": object()})
        pipe.execute.assert_not_awaited()

    def test_invalid_expiry_is_rejected_at_startup(self) -> None:
        for ttl in (0, -1, True):
            with self.assertRaises(RedisStoreTTLError):
                RedisConfig(session_ttl=ttl)


if __name__ == "__main__":
    unittest.main()
