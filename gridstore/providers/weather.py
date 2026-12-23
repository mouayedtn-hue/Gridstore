"""Weather from the Open-Meteo Historical Forecast API (DWD ICON model), CC BY 4.0, attribution required."""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .constants import LOCAL_TIME_ZONE
from .date_ranges import split_into_chunks
from .disk_cache import DiskCache
from .http_client import HttpClient, ProviderError

WEATHER_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
WEATHER_VARS = ["temperature_2m", "wind_speed_100m", "shortwave_radiation"]
DAYS_PER_REQUEST = 60            # small pieces: a failed piece is cheap to repeat and is cached when it succeeds
CACHE_MAX_AGE_S = 24 * 3600


@dataclass(frozen=True)
class WeatherPoint:
    """One place whose weather is averaged into Germany-wide features."""
    name: str
    latitude: float
    longitude: float
    is_north_coast: bool = False


# Spread over Germany so wind and sun are not a one-city guess.
WEATHER_POINTS = (
    WeatherPoint("Husum", 54.48, 9.05, True), WeatherPoint("Hamburg", 53.55, 9.99, True),
    WeatherPoint("Berlin", 52.52, 13.40), WeatherPoint("Dortmund", 51.51, 7.47),
    WeatherPoint("Frankfurt", 50.11, 8.68), WeatherPoint("Munich", 48.14, 11.58),
)


def parse_open_meteo(payload, points: tuple[WeatherPoint, ...] = WEATHER_POINTS) -> pd.DataFrame:
    """Average the point forecasts into a few Germany-wide features (names start with 'wx_')."""
    locations = payload if isinstance(payload, list) else [payload]
    if len(locations) != len(points):
        raise ProviderError(f"Open-Meteo returned {len(locations)} locations, expected {len(points)}.")
    frames = [_location_frame(location) for location in locations]
    mean = sum(frames) / len(frames)
    features = pd.DataFrame({"wx_radiation": mean["shortwave_radiation"], "wx_wind": mean["wind_speed_100m"],
                             "wx_temp": mean["temperature_2m"]})
    features["wx_wind_north"] = _north_coast_wind(frames, points, fallback=features["wx_wind"])
    features.index = features.index.tz_convert(LOCAL_TIME_ZONE).tz_localize(None)
    return features.sort_index().groupby(level=0).mean().resample("h").mean()


def _location_frame(location: dict) -> pd.DataFrame:
    hourly = location.get("hourly")
    if not hourly or "time" not in hourly:
        raise ProviderError("Open-Meteo answer has no hourly data.")
    index = pd.to_datetime(hourly["time"], utc=True)
    columns = {name: pd.to_numeric(pd.Series(hourly.get(name, [np.nan] * len(index))), errors="coerce").values
               for name in WEATHER_VARS}
    return pd.DataFrame(columns, index=index)


def _north_coast_wind(frames: list[pd.DataFrame], points, fallback: pd.Series) -> pd.Series:
    north = [frame["wind_speed_100m"] for frame, point in zip(frames, points, strict=True) if point.is_north_coast]
    return sum(north) / len(north) if north else fallback


class OpenMeteoWeatherProvider:
    """Role: download the weather features for a period."""

    def __init__(self, client: HttpClient, cache: DiskCache, points: tuple[WeatherPoint, ...] = WEATHER_POINTS,
                 pause: Callable[[float], None] = time.sleep):
        self._client = client
        self._cache = cache
        self._points = points
        self._pause = pause

    def fetch(self, start: str, end: str) -> pd.DataFrame:
        """Hourly weather features (local time) between the two ISO dates."""
        pieces = [self._fetch_chunk(first, last)
                  for first, last in split_into_chunks(pd.Timestamp(start), pd.Timestamp(end), DAYS_PER_REQUEST)]
        return pd.concat(pieces).groupby(level=0).mean()

    def _fetch_chunk(self, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
        def download() -> pd.DataFrame:
            payload = self._client.get_json(WEATHER_URL, self._request_params(first, last))
            self._pause(0.5)
            return parse_open_meteo(payload, self._points)

        return self._cache.get_or_build("weather", f"{first.date()}{last.date()}", download, CACHE_MAX_AGE_S)

    def _request_params(self, first: pd.Timestamp, last: pd.Timestamp) -> dict:
        one_day = pd.Timedelta(days=1)       # one extra day BEFORE the period: local midnight is still the previous UTC day
        return {"latitude": ",".join(str(p.latitude) for p in self._points),
                "longitude": ",".join(str(p.longitude) for p in self._points),
                "start_date": (first - one_day).date().isoformat(), "end_date": last.date().isoformat(),
                "hourly": ",".join(WEATHER_VARS), "timezone": "UTC", "wind_speed_unit": "ms"}
