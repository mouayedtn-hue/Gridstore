import numpy as np
import pandas as pd
import pytest

from gridstore.data import synthetic_market
from gridstore.data.synthetic import (
    _assemble,
    _simulate_gas,
    _simulate_load,
    _simulate_price,
    _simulate_solar,
    _simulate_wind,
)

HOURS = np.tile(np.arange(24), 7)                                   # one week of hour-of-day values


def rng():
    return np.random.default_rng(0)


def test_market_is_hourly_and_reproducible():
    first, second = synthetic_market(days=10, seed=1), synthetic_market(days=10, seed=1)
    assert len(first) == 240 and first.index.freq is not None
    pd.testing.assert_frame_equal(first, second)


def test_market_has_price_and_forecast_columns():
    assert list(synthetic_market(days=3).columns) == ["price", "load_fc", "wind_fc", "solar_fc"]


def test_different_seeds_give_different_markets():
    assert not synthetic_market(days=5, seed=1)["price"].equals(synthetic_market(days=5, seed=2)["price"])


def test_more_gas_makes_prices_higher():
    cheap, dear = synthetic_market(days=30, seed=1, gas_level=0.5), synthetic_market(days=30, seed=1, gas_level=2.0)
    assert dear["price"].mean() > cheap["price"].mean()


def test_load_is_lower_at_weekends():
    season = np.zeros(168)
    weekday = _simulate_load(rng(), HOURS, season, np.ones(168, bool))
    weekend = _simulate_load(rng(), HOURS, season, np.zeros(168, bool))
    assert weekend.mean() < weekday.mean()


def test_wind_stays_between_zero_and_its_capacity():
    wind = _simulate_wind(rng(), np.zeros(2000), 2000, wind_scale=1.5)
    assert wind.min() >= 0 and wind.max() <= 60 * 1.5


def test_wind_is_slowly_changing():
    wind = _simulate_wind(rng(), np.zeros(2000), 2000, wind_scale=1.0)
    assert np.abs(np.diff(wind)).mean() < wind.std()


def test_solar_is_zero_at_night_and_positive_at_noon():
    solar = _simulate_solar(rng(), HOURS, np.zeros(168), days=7, solar_scale=1.0)
    assert (solar[HOURS == 2] == 0).all() and (solar[HOURS == 12] > 0).all()


def test_gas_price_is_constant_within_a_day_and_scales_with_level():
    gas = _simulate_gas(rng(), days=5, gas_level=1.0).reshape(5, 24)
    assert (gas == gas[:, :1]).all()
    assert _simulate_gas(rng(), 5, 2.0)[0] == pytest.approx(2 * gas[0, 0])


def test_negative_prices_are_damped():
    price = _simulate_price(rng(), residual_load=np.full(500, -100.0), gas=np.zeros(500))
    assert price.mean() > -150                                      # undamped it would be about -297


def test_assemble_builds_named_table_with_nonnegative_forecasts():
    index = pd.date_range("2024-01-01", periods=48, freq="h")
    table = _assemble(rng(), index, np.ones(48), np.full(48, 50.0), np.ones(48), np.ones(48))
    assert table.index.name == "timestamp" and (table[["wind_fc", "solar_fc"]] >= 0).all().all()
    assert list(table.columns) == ["price", "load_fc", "wind_fc", "solar_fc"]
