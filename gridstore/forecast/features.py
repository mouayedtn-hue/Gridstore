"""Input columns for the model. Rule that prevents information leakage: a forecast for hour t may only
use prices up to t-24 (yesterday's value for the same hour is known when you bid). Weather, load and
renewable inputs are used as *forecasts* that are known the day before."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import EXOG
from .naive import naive_weekday

try:                                    # optional: German public holidays
    import holidays as _holidays
except ImportError:                     # pragma: no cover
    _holidays = None

PRICE_LAGS = (24, 48, 168)              # hours back; never less than 24
WEATHER_PREFIX = "wx_"


def build_features(table: pd.DataFrame) -> pd.DataFrame:
    """Features for hour t. Price-based ones only use values from t-24 or earlier."""
    price = table["price"]
    parts = [_lag_features(price), _rolling_features(price), naive_weekday(price).rename("ref"),
             _calendar_features(table.index), _external_features(table)]
    return pd.concat(parts, axis=1)


def _lag_features(price: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({f"lag_{lag}": price.shift(lag) for lag in PRICE_LAGS})


def _rolling_features(price: pd.Series) -> pd.DataFrame:
    """Statistics of the last 24 / 168 hours that were known at bidding time (everything is shifted by 24 h)."""
    known = price.shift(24)
    return pd.DataFrame({"prev24_mean": known.rolling(24).mean(), "prev24_min": known.rolling(24).min(),
                         "prev24_max": known.rolling(24).max(), "prev24_std": known.rolling(24).std(),
                         "prev168_mean": known.rolling(168).mean()})


def _calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    day_of_week, day_of_year = index.day_of_week.values, index.day_of_year.values
    return pd.DataFrame({"hour": index.hour.values, "dow": day_of_week, "weekend": (day_of_week >= 5).astype(int),
                         "holiday": holiday_flag(index), "doy_sin": np.sin(2 * np.pi * day_of_year / 365.25),
                         "doy_cos": np.cos(2 * np.pi * day_of_year / 365.25)}, index=index)


def holiday_flag(index: pd.DatetimeIndex) -> np.ndarray:
    """1 for public holidays in North Rhine-Westphalia, otherwise 0."""
    if _holidays is None:
        return np.zeros(len(index), dtype=int)
    calendar = _holidays.country_holidays("DE", subdiv="NW", years=range(index.year.min(), index.year.max() + 1))
    return np.array([day in calendar for day in index.date], dtype=int)


def _external_features(table: pd.DataFrame) -> pd.DataFrame:
    """Forecast columns and weather columns of the input table, plus two derived columns."""
    features = pd.DataFrame(index=table.index)
    for name in table.columns:
        if name in EXOG or name.startswith(WEATHER_PREFIX):
            features[name] = table[name]
    if "wx_wind" in table:
        features["wx_wind3"] = table["wx_wind"] ** 3               # wind power grows with speed cubed
    if all(name in table for name in EXOG):
        features["residual_fc"] = table["load_fc"] - table["wind_fc"] - table["solar_fc"]
    return features
