"""The data a search returns."""

from dataclasses import dataclass
from typing import Any


@dataclass
class SearchResult:
    """One matching record, best matches first in a result list."""

    record_id: Any
    # Higher is better. Scores from the two kinds of search are not comparable.
    relevance_score: float
    record_fields: dict[str, Any]
