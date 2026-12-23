"""Load the price table for the chosen source. No widgets here, so everything can be tested without a browser."""
from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from ..providers import ProviderError
from .settings import MarketSelection

PRICE_ATTRIBUTION = "Prices: Bundesnetzagentur | SMARD.de (CC BY 4.0)"
WEATHER_ATTRIBUTION = "Weather data by Open-Meteo.com (CC BY 4.0), DWD ICON model."
LIVE_ATTRIBUTION = f"{PRICE_ATTRIBUTION}, via Energy-Charts / Fraunhofer ISE. {WEATHER_ATTRIBUTION}"

PricesSource = Callable[[str, str], pd.DataFrame]
WeatherSource = Callable[[str, str], pd.DataFrame]
CsvParser = Callable[[bytes], pd.DataFrame]


class MarketNotReadyError(Exception):
    """The data could not be loaded. `level` is the Streamlit message type: 'error', 'warning' or 'info'."""

    def __init__(self, level: str, message: str):
        super().__init__(message)
        self.level = level
        self.message = message


def add_weather(data: pd.DataFrame, failures: dict, weather_source: WeatherSource) -> tuple[pd.DataFrame, str]:
    """Join weather columns to the prices. Returns the table and a warning text (empty if all went well).

    A failed download is stored in `failures` and not repeated, so the app does not wait for the same
    error again after every click. Clearing `failures` allows a new attempt.
    """
    period = (str(data.index[0].date()), str(data.index[-1].date()))
    if period not in failures:
        try:
            return data.join(weather_source(*period), how="left"), ""
        except ProviderError as error:
            failures[period] = str(error)
    return data, ("Weather could not be loaded, so the forecast uses prices only. "
                  f"Reason: {failures[period]}\n\nPress **Load / refresh data** to try again.")


def live_market(start: str, end: str, with_weather: bool, failures: dict,
                prices_source: PricesSource, weather_source: WeatherSource) -> MarketSelection:
    """Prices (and optionally weather) from the web services. Raises MarketNotReadyError if the prices fail."""
    try:
        data = prices_source(start, end)
    except ProviderError as error:
        raise MarketNotReadyError("error", f"Could not load prices.\n\n{error}\n\n"
                                      "You can download a CSV from SMARD instead and use *Upload CSV*.") from error
    warning = ""
    if with_weather:
        data, warning = add_weather(data, failures, weather_source)
    return MarketSelection(data, LIVE_ATTRIBUTION, warning)


def uploaded_market(raw: bytes, with_weather: bool, failures: dict,
                    csv_parser: CsvParser, weather_source: WeatherSource) -> MarketSelection:
    """Prices from an uploaded CSV file (and optionally weather). Raises MarketNotReadyError if the file is unreadable."""
    try:
        data = csv_parser(raw)
    except (ValueError, IndexError, KeyError) as error:       # unreadable, empty or unexpected file layout
        raise MarketNotReadyError("error", f"Could not read the file: {error}") from error
    warning = ""
    if with_weather:
        data, warning = add_weather(data, failures, weather_source)
    attribution = f"{PRICE_ATTRIBUTION}." + (f" {WEATHER_ATTRIBUTION}" if with_weather else "")
    return MarketSelection(data, attribution, warning)
