"""Errors raised by this package.

Catch ``RedisStoreError`` to handle every failure alike, or a narrower class
when one kind of failure needs its own handling.
"""


class RedisStoreError(Exception):
    """Base class for all errors from this package."""


class RedisStoreConnectionError(RedisStoreError):
    """Redis is unreachable, or ``connect()`` has not been called."""


class RedisStoreAuthenticationError(RedisStoreConnectionError):
    """Redis rejected the credentials."""


class RedisStoreOperationError(RedisStoreError):
    """A command failed, or the circuit breaker is open."""


class RedisStoreSerializationError(RedisStoreError):
    """A value could not be converted to or from JSON."""


class RedisStoreTTLError(RedisStoreError):
    """An expiry time is not a positive whole number of seconds."""
