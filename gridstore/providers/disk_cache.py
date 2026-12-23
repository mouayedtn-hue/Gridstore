"""A tiny file cache so a finished download is never repeated."""
from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd


class DiskCache:
    """Role: store DataFrames as CSV files and return them while they are fresh."""

    def __init__(self, folder: Path | str = "data_cache", clock: Callable[[], float] = time.time):
        self.folder = Path(folder)
        self._clock = clock

    def get_or_build(self, name: str, key: str, build: Callable[[], pd.DataFrame],
                     max_age_s: float) -> pd.DataFrame:
        """Return the cached table, or call `build()`, store its result and return it."""
        path = self._path(name, key)
        if self._is_fresh(path, max_age_s):
            return pd.read_csv(path, index_col=0, parse_dates=True)
        table = build()
        self.folder.mkdir(parents=True, exist_ok=True)
        table.to_csv(path)
        return table

    def _path(self, name: str, key: str) -> Path:
        digest = hashlib.md5(key.encode()).hexdigest()[:10]
        return self.folder / f"{name}_{digest}.csv"

    def _is_fresh(self, path: Path, max_age_s: float) -> bool:
        return path.exists() and self._clock() - path.stat().st_mtime < max_age_s
