"""A toy market with German-like patterns, for offline use. NOT real data.

price = f(residual load) + gas cost + noise, so renewables push prices down and low-wind evenings push them up.
Day-ahead forecasts = actual values + noise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Calibration of the toy price formula (tuned so the demo resembles German day-ahead prices)
GAS_MULT, SLOPE, CENTER = 1.2, 2.2, 35.0
NEGATIVE_PRICE_DAMPING = 0.35         # negative prices are shallow
SPIKE_PROBABILITY = 0.004             # share of hours with a price spike


def synthetic_market(days: int = 540, seed: int = 0, start: str = "2023-01-01", wind_scale: float = 1.0,
                     solar_scale: float = 1.0, gas_level: float = 1.0) -> pd.DataFrame:
    """Hourly table with 'price' and the forecast columns load_fc, wind_fc, solar_fc."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=days * 24, freq="h")
    hour, day_of_year = index.hour.values, index.day_of_year.values
    is_weekday = index.day_of_week.values < 5
    season = np.cos(2 * np.pi * (day_of_year - 15) / 365)             # +1 in winter, -1 in summer

    load = _simulate_load(rng, hour, season, is_weekday)
    wind = _simulate_wind(rng, season, len(index), wind_scale)
    solar = _simulate_solar(rng, hour, season, days, solar_scale)
    gas = _simulate_gas(rng, days, gas_level)
    price = _simulate_price(rng, load - wind - solar, gas)
    return _assemble(rng, index, price, load, wind, solar)


def _simulate_load(rng, hour, season, is_weekday) -> np.ndarray:
    daily = 0.12 * np.sin(2 * np.pi * (hour - 9) / 24) + 0.08 * np.sin(4 * np.pi * (hour - 6) / 24)
    load = 55 * (1 + 0.10 * season + daily) * np.where(is_weekday, 1.0, 0.9)
    return load + rng.normal(0, 1.2, len(hour))


def _simulate_wind(rng, season, hours: int, wind_scale: float) -> np.ndarray:
    """Wind is a slow AR(1) process: today's wind is mostly yesterday's wind."""
    ar = np.zeros(hours)
    for t in range(1, hours):
        ar[t] = 0.97 * ar[t - 1] + rng.normal(0, 0.25)
    return np.clip(14 * wind_scale * (1 + 0.35 * season) * (1 + ar), 0, 60 * wind_scale)


def _simulate_solar(rng, hour, season, days: int, solar_scale: float) -> np.ndarray:
    sun = np.clip(np.sin(np.pi * (hour - 5.5) / 15), 0, None)         # daylight bell
    cloud = np.repeat(np.clip(rng.beta(4, 2, days), 0.15, 1), 24)     # one cloud factor per day
    return 50 * solar_scale * sun * (0.55 - 0.45 * season) * cloud


def _simulate_gas(rng, days: int, gas_level: float) -> np.ndarray:
    """Gas price: a random walk, constant within a day."""
    return np.repeat(40 * gas_level * np.exp(np.cumsum(rng.normal(0, 0.02, days))), 24)


def _simulate_price(rng, residual_load: np.ndarray, gas: np.ndarray) -> np.ndarray:
    price = GAS_MULT * gas + SLOPE * (residual_load - CENTER)
    price = np.where(price < 0, price * NEGATIVE_PRICE_DAMPING, price)
    n = len(price)
    return price + rng.normal(0, 4, n) + (rng.random(n) < SPIKE_PROBABILITY) * rng.uniform(80, 250, n)


def _assemble(rng, index, price, load, wind, solar) -> pd.DataFrame:
    n = len(index)
    table = pd.DataFrame({"price": price}, index=index)
    table["load_fc"] = load + rng.normal(0, 1.5, n)
    table["wind_fc"] = np.clip(wind * (1 + rng.normal(0, 0.12, n)), 0, None)
    table["solar_fc"] = np.clip(solar * (1 + rng.normal(0, 0.10, n)), 0, None)
    table.index.name = "timestamp"
    return table
