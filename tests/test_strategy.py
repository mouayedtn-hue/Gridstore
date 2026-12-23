import numpy as np
import pandas as pd
import pytest

from gridstore.data import synthetic_market
from gridstore.optimization import END_RULES, run_strategy
from gridstore.optimization.strategy import RESULT_COLUMNS, _complete_days
from gridstore.storage import PRESETS

TECH = PRESETS["Lithium-ion battery"]


def test_perfect_foresight_beats_naive():
    prices = synthetic_market(days=60, seed=3)["price"]
    perfect = run_strategy(prices, prices, TECH)["revenue"].sum()
    naive = run_strategy(prices, prices.shift(24), TECH)["revenue"].sum()
    assert perfect >= naive - 1e-6 and perfect > 0


def test_both_end_rules_run():
    prices = synthetic_market(days=20, seed=2)["price"]
    for rule in END_RULES:
        assert len(run_strategy(prices, prices, TECH, end_rule=rule)) > 0


def test_unknown_end_rule_is_rejected():
    prices = synthetic_market(days=5, seed=2)["price"]
    with pytest.raises(ValueError):
        run_strategy(prices, prices, TECH, end_rule="nonsense")


def test_result_has_one_row_per_hour_and_the_expected_columns():
    prices = synthetic_market(days=10, seed=1)["price"]
    result = run_strategy(prices, prices, TECH)
    assert list(result.columns) == RESULT_COLUMNS and len(result) == 240
    assert result.index.equals(prices.index)


def test_revenue_is_paid_at_actual_not_forecast_prices():
    prices = synthetic_market(days=5, seed=1)["price"]
    result = run_strategy(prices, prices * 2, TECH)
    wear = TECH.degradation_eur_per_mwh * (result["charge_mw"] + result["discharge_mw"])
    expected = result["price"] * (result["discharge_mw"] - result["charge_mw"]) - wear
    assert result["revenue"].to_numpy() == pytest.approx(expected.to_numpy())


def test_days_with_missing_hours_or_forecasts_are_skipped():
    prices = synthetic_market(days=4, seed=1)["price"]
    forecast = prices.copy()
    forecast.iloc[30] = np.nan                       # day 2 has a gap in the forecast
    result = run_strategy(prices, forecast, TECH)
    assert len(result) == 72 and pd.Timestamp("2023-01-02") not in set(result.index.normalize())


def test_no_complete_day_gives_empty_table_with_columns():
    prices = synthetic_market(days=1, seed=1)["price"].iloc[:10]
    result = run_strategy(prices, prices, TECH)
    assert result.empty and list(result.columns) == RESULT_COLUMNS


def test_complete_days_yields_one_position_array_per_full_day():
    prices = synthetic_market(days=3, seed=1)["price"].iloc[:60]       # 2 full days + 12 hours
    days = list(_complete_days(prices, prices))
    assert len(days) == 2 and all(len(positions) == 24 for positions in days)


def test_strategy_never_charges_and_discharges_in_the_same_hour_even_at_negative_prices():
    index = pd.date_range("2024-01-01", periods=48, freq="h")
    day = np.full(24, 50.0)
    day[:3] = -100.0
    prices = pd.Series(np.tile(day, 2), index=index)
    from helpers import lossless
    result = run_strategy(prices, prices, lossless(round_trip_eff=0.5, soc_start=1.0))
    assert not ((result["charge_mw"] > 1e-7) & (result["discharge_mw"] > 1e-7)).any()


def test_complete_day_dates_lists_only_days_with_all_hours_known():
    from gridstore.optimization import complete_day_dates
    prices = synthetic_market(days=4, seed=1)["price"]
    forecast = prices.copy()
    forecast.iloc[30] = np.nan
    assert list(complete_day_dates(prices, forecast)) == [prices.index[0].normalize(), prices.index[48].normalize(),
                                                          prices.index[72].normalize()]
