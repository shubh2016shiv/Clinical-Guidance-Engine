"""Create the Redis connection from this application's settings.

``redis_session_store`` is reusable and knows nothing about this app. This file
is the one place where the app's settings are handed to it.
"""

from src.config import get_settings

from .redis_session_store import RedisConfig, RedisConnection


def create_redis_connection() -> RedisConnection:
    """Return an unconnected Redis connection configured from the app's settings."""
    settings = get_settings()
    return RedisConnection(
        RedisConfig(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
            password=settings.redis_password,
            ssl=settings.redis_ssl,
            max_connections=settings.redis_max_connections,
            socket_timeout=settings.redis_socket_timeout,
            socket_connect_timeout=settings.redis_socket_connect_timeout,
            retry_attempts=settings.redis_retry_max_attempts,
            retry_base_delay=settings.redis_retry_base_delay,
            retry_max_delay=settings.redis_retry_max_delay,
            circuit_breaker_fail_max=settings.redis_circuit_breaker_fail_max,
            circuit_breaker_timeout=settings.redis_circuit_breaker_timeout,
            key_prefix=settings.redis_key_prefix,
            session_ttl=settings.redis_default_session_ttl,
        )
    )
