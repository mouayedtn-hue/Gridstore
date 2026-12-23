"""Live data providers (need internet). Use fetch_prices / fetch_weather for the default set-up."""
from __future__ import annotations

import pandas as pd

from .disk_cache import DiskCache
from .http_client import HttpClient, ProviderError
from .prices import EnergyChartsPriceProvider
from .weather import OpenMeteoWeatherProvider

__all__ = ["ProviderError", "fetch_prices", "fetch_weather"]


def fetch_prices(start: str, end: str) -> pd.Series:
    """Hourly German day-ahead prices (EUR/MWh) for the period."""
    return EnergyChartsPriceProvider(HttpClient(), DiskCache()).fetch(start, end)


def fetch_weather(start: str, end: str) -> pd.DataFrame:
    """Hourly Germany-wide weather features for the period."""
    return OpenMeteoWeatherProvider(HttpClient(), DiskCache()).fetch(start, end)
