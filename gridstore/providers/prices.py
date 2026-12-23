"""Day-ahead prices from Energy-Charts (Fraunhofer ISE). DE-LU prices are CC BY 4.0,
source Bundesnetzagentur | SMARD.de. The service allows only about 2 requests per minute."""
from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from .constants import LOCAL_TIME_ZONE
from .date_ranges import split_into_chunks
from .disk_cache import DiskCache
from .http_client import HttpClient, ProviderError

PRICE_URL = "https://api.energy-charts.info/v2/price"
DAYS_PER_REQUEST = 365
CACHE_MAX_AGE_S = 6 * 3600


def parse_energy_charts_price(payload: dict) -> pd.Series:
    """Turn the JSON answer into hourly prices in local time (no time-zone marker)."""
    rows = payload.get("data") or []
    if not rows:
        raise ProviderError("Energy-Charts returned no price data for this period.")
    timestamps = pd.to_datetime([row["timestamp"] for row in rows], utc=True)
    prices = [_price_of(row) for row in rows]
    return _to_local_hourly(timestamps, prices).dropna()


def _price_of(row: dict) -> float:
    values = row.get("values") or {}
    key = "price" if "price" in values else next(iter(values), None)
    return values.get(key) if key else np.nan


def _to_local_hourly(index_utc: pd.DatetimeIndex, values) -> pd.Series:
    series = pd.Series(pd.to_numeric(pd.Series(values), errors="coerce").values, index=index_utc)
    series.index = series.index.tz_convert(LOCAL_TIME_ZONE).tz_localize(None)   # same convention as the SMARD loader
    return series.sort_index().resample("h").mean()


class EnergyChartsPriceProvider:
    """Role: download hourly day-ahead prices for a period."""

    def __init__(self, client: HttpClient, cache: DiskCache, pause: Callable[[float], None] = time.sleep):
        self._client = client
        self._cache = cache
        self._pause = pause

    def fetch(self, start: str, end: str, bidding_zone: str = "DE-LU") -> pd.Series:
        """Hourly prices in EUR/MWh between the two ISO dates (both included)."""
        pieces = [self._fetch_chunk(first, last, bidding_zone)
                  for first, last in split_into_chunks(pd.Timestamp(start), pd.Timestamp(end), DAYS_PER_REQUEST)]
        return pd.concat(pieces)["price"].groupby(level=0).mean().rename("price")

    def _fetch_chunk(self, first: pd.Timestamp, last: pd.Timestamp, bidding_zone: str) -> pd.DataFrame:
        def download() -> pd.DataFrame:
            payload = self._client.get_json(PRICE_URL, {"bzn": bidding_zone, "start": first.date().isoformat(),
                                                         "end": last.date().isoformat()})
            self._pause(1)                                   # be polite: the service has a strict rate limit
            return parse_energy_charts_price(payload).to_frame("price")

        return self._cache.get_or_build("price", f"{bidding_zone}{first.date()}{last.date()}", download,
                                        CACHE_MAX_AGE_S)
