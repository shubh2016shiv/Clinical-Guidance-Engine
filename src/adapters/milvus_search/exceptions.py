"""Errors raised by this package.

Catch ``MilvusSearchError`` to handle every failure alike, or a narrower class
when one kind of failure needs its own handling.
"""


class MilvusSearchError(Exception):
    """Base class for all errors from this package."""


class MilvusSearchConnectionError(MilvusSearchError):
    """Milvus cannot be reached, or the client has been closed."""


class MilvusSearchCollectionError(MilvusSearchError):
    """The collection is missing or cannot be used."""


class MilvusSearchDimensionError(MilvusSearchError):
    """A vector has a different size from the ones stored in the collection."""


class MilvusSearchQueryError(MilvusSearchError):
    """A search failed."""
