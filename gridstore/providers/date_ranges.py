"""Helper to cut a long period into pieces that a web service accepts."""
from __future__ import annotations

import pandas as pd


def split_into_chunks(start: pd.Timestamp, end: pd.Timestamp, days: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Split start..end (both included) into consecutive pieces of at most `days` days."""
    if days < 1:
        raise ValueError("days must be at least 1")
    chunks = []
    first = start
    while first <= end:
        last = min(first + pd.Timedelta(days=days - 1), end)
        chunks.append((first, last))
        first += pd.Timedelta(days=days)
    return chunks
