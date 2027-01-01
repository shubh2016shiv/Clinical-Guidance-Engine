"""Settings for the connection and the session store."""

from dataclasses import dataclass

from .exceptions import RedisStoreTTLError


def validate_ttl(ttl: int) -> int:
    """Return ``ttl``, rejecting values that would delete data or keep it forever."""
    if isinstance(ttl, bool) or not isinstance(ttl, int) or ttl <= 0:
        raise RedisStoreTTLError("Redis TTL must be a positive integer number of seconds")
    return ttl


@dataclass
class RedisConfig:
    """Connection, resilience and storage settings. Times are in seconds."""

    # Where Redis is and how to sign in.
    host: str = "localhost"
    port: int = 6381
    db: int = 0
    password: str | None = None
    ssl: bool = False

    # Connection limits.
    max_connections: int = 50
    socket_timeout: int = 5
    socket_connect_timeout: int = 5

    # A failed command is retried with growing delays.
    retry_attempts: int = 3
    retry_base_delay: float = 0.1
    retry_max_delay: float = 2.0

    # After this many failures in a row, commands are refused for a while.
    circuit_breaker_fail_max: int = 5
    circuit_breaker_timeout: int = 30

    # Stored data.
    key_prefix: str = "chat_sessions"
    session_ttl: int = 7200
    # Older messages are dropped once a session holds this many.
    max_messages: int = 20

    def __post_init__(self) -> None:
        # Fail at startup, not on the first write.
        validate_ttl(self.session_ttl)
