import datetime as dt

import numpy as np
import pandas as pd
import pytest
from helpers import lossless

from gridstore.data import synthetic_market
from gridstore.optimization import run_strategy
from gridstore.services import analysis as an
from gridstore.storage import PRESETS

TECH = PRESETS["Lithium-ion battery"]
PRICES = synthetic_market(days=30, seed=3)["price"]


def comparison(naive_factor=1.0) -> an.StrategyComparison:
    return an.compare_strategies(PRICES, PRICES, PRICES.shift(24) * naive_factor, TECH, "value")


def test_compare_strategies_runs_three_strategies():
    result = comparison()
    assert set(result.simulations) == set(an.STRATEGIES) and set(result.summaries) == set(an.STRATEGIES)


def test_perfect_forecast_captures_everything_and_gains_over_naive():
    result = comparison()
    assert result.capture_share == pytest.approx(1.0) and result.gain_eur > 0
    assert result.days == 29                       # day 1 has no naive forecast, so it is dropped for every strategy


def test_gain_per_mw_year_is_scaled_to_a_year_and_one_megawatt():
    result = comparison()
    assert result.gain_eur_per_mw_year == pytest.approx(result.gain_eur / TECH.power_mw * 365 / result.days)


def test_capture_share_is_nan_if_nothing_can_be_earned():
    flat = pd.Series(50.0, index=PRICES.index)
    result = an.compare_strategies(flat, flat, flat, TECH, "value")
    assert np.isnan(result.capture_share)


def test_custom_simulate_function_is_used():
    calls = []

    def spy(actual, plan, tech, end_rule):
        calls.append(end_rule)
        return run_strategy(actual, plan, tech, end_rule)

    an.compare_strategies(PRICES, PRICES, PRICES, TECH, "strict", simulate=spy)
    assert calls == ["strict"] * 3


def test_summary_table_has_one_row_per_strategy():
    table = an.summary_table(comparison())
    assert list(table.index) == list(an.STRATEGIES)
    assert list(table.columns) == ["total_eur", "eur_per_mw_year", "full_cycles_per_year"]


def test_cumulative_revenue_never_exceeds_its_final_value_and_is_daily():
    cumulative = an.cumulative_revenue(comparison().simulations["perfect"])
    assert len(cumulative) == 29 and cumulative.iloc[-1] == pytest.approx(cumulative.max())


def test_monthly_revenue_sums_to_total():
    result = comparison()
    monthly = an.monthly_revenue(result.simulations)
    assert monthly["perfect"].sum() == pytest.approx(result.summaries["perfect"].total_eur)


def test_adapt_technology_changes_only_power_and_cycle_limit():
    adapted = an.adapt_technology(TECH, power_mw=5, max_cycles_per_day=2.0)
    assert adapted.power_mw == 5 and adapted.max_cycles_per_day == 2.0
    assert adapted.duration_h == TECH.duration_h and adapted.round_trip_eff == TECH.round_trip_eff


def test_technology_comparison_has_one_row_per_technology():
    techs = [TECH, PRESETS["Pumped hydro"]]
    table = an.technology_comparison(PRICES, PRICES, techs, "value")
    assert list(table.index) == [TECH.name, "Pumped hydro"]
    assert table["Captured"].tolist() == pytest.approx([1.0, 1.0])     # a perfect forecast captures everything


def test_sizing_analysis_uses_the_last_days_only_and_one_row_per_duration():
    table = an.sizing_analysis(PRICES, PRICES, TECH, [1, 2, 4], "value", last_days=10)
    assert list(table.index) == [1, 2, 4] and list(table.columns) == ["Perfect foresight", "Selected forecast"]
    assert table["Perfect foresight"].is_monotonic_increasing          # more storage never earns less


def test_extra_revenue_per_extra_hour():
    sizing = pd.DataFrame({"Selected forecast": [100.0, 160.0, 200.0]}, index=pd.Index([1, 2, 4], name="Duration (h)"))
    assert an.extra_revenue_per_extra_hour(sizing).tolist()[1:] == [60.0, 20.0]


def test_mean_abs_error_by_hour_has_24_values():
    error = an.mean_abs_error_by_hour(PRICES, PRICES + 2.0)
    assert len(error) == 24 and error.tolist() == pytest.approx([2.0] * 24)


def test_price_by_hour_and_month_shape():
    table = an.price_by_hour_and_month(PRICES)
    assert table.shape == (24, 1) and table.index.tolist() == list(range(24))


def test_rows_of_day_selects_one_calendar_day():
    rows = an.rows_of_day(PRICES.to_frame(), dt.date(2023, 1, 5))
    assert len(rows) == 24 and set(rows.index.date) == {dt.date(2023, 1, 5)}


# ---- fair comparison on common days ----
def _two_price_days(days=3):
    index = pd.date_range("2024-01-01", periods=24 * days, freq="h")
    return pd.Series(np.tile(np.r_[10.0, 100.0, np.full(22, 50.0)], days), index=index)


def test_restrict_to_common_days_drops_days_that_are_incomplete_for_any_plan():
    actual = _two_price_days()
    gap_on_day_two = actual.copy()
    gap_on_day_two.iloc[30] = np.nan
    gap_on_day_three = actual.copy()
    gap_on_day_three.iloc[60] = np.nan
    kept_actual, plans = an.restrict_to_common_days(actual, {"a": gap_on_day_two, "b": gap_on_day_three})
    assert len(kept_actual) == 24 and kept_actual.index[0] == pd.Timestamp("2024-01-01")
    assert all(len(plan) == 24 and plan.notna().all() for plan in plans.values())


def test_restrict_to_common_days_without_plans_returns_the_inputs():
    actual = _two_price_days()
    kept_actual, plans = an.restrict_to_common_days(actual, {})
    assert kept_actual is actual and plans == {}


def test_compare_strategies_simulates_every_strategy_on_the_same_days():
    actual = _two_price_days()
    model = actual.copy()
    model.iloc[30] = np.nan                              # the model has no forecast for day two
    result = an.compare_strategies(actual, model, actual, lossless(), "value")
    assert {len(simulation) for simulation in result.simulations.values()} == {48}
    assert result.capture_share == pytest.approx(1.0)


def test_technology_comparison_and_sizing_use_common_days():
    actual = _two_price_days(days=4)
    forecast = actual.copy()
    forecast.iloc[30] = np.nan
    calls = []

    def spy(prices, plan, tech, end_rule):
        calls.append(len(prices))
        return run_strategy(prices, plan, tech, end_rule)

    an.technology_comparison(actual, forecast, [lossless()], "value", simulate=spy)
    an.sizing_analysis(actual, forecast, lossless(), [1, 2], "value", simulate=spy)
    assert set(calls) == {72}                            # day two is gone in every simulation
