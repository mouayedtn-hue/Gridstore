import plotly.graph_objects as go
import pytest

from gridstore.data import synthetic_market
from gridstore.forecast import walk_forward
from gridstore.services import analysis as an
from gridstore.storage import PRESETS
from gridstore.ui import charts

TECH = PRESETS["Lithium-ion battery"]


@pytest.fixture(scope="module")
def prices():
    return synthetic_market(days=40, seed=2)["price"]


@pytest.fixture(scope="module")
def comparison(prices):
    return an.compare_strategies(prices, prices, prices.shift(24), TECH, "value")


def test_cumulative_revenue_chart_has_one_line_per_strategy(comparison):
    fig = charts.cumulative_revenue_chart(comparison.simulations)
    assert isinstance(fig, go.Figure) and len(fig.data) == 3


def test_monthly_revenue_chart_has_one_bar_series_per_strategy(comparison):
    assert len(charts.monthly_revenue_chart(comparison.simulations).data) == 3


def test_daily_schedule_chart_has_price_forecast_power_and_charge_level(comparison):
    day = an.rows_of_day(comparison.simulations["model"], comparison.simulations["model"].index[30].date())
    fig = charts.daily_schedule_chart(day, TECH.energy_mwh)
    assert len(fig.data) == 5 and list(fig.data[4].y)[0] == day["soc_mwh"].iloc[0] / TECH.energy_mwh * 100


def test_forecast_week_chart_shows_seven_days(prices):
    forecasts = walk_forward(synthetic_market(days=200, seed=2), min_train_days=100, models=())
    actual = synthetic_market(days=200, seed=2)["price"].loc[forecasts.index]
    fig = charts.forecast_week_chart(actual, forecasts, "naive_day", first_day=3)
    assert len(fig.data) == 3 and all(len(trace.y) == 168 for trace in fig.data)


def test_hourly_error_chart_has_24_bars(prices):
    assert len(charts.hourly_error_chart(an.mean_abs_error_by_hour(prices, prices + 1)).data[0].x) == 24


def test_technology_chart_has_two_bar_series(prices):
    table = an.technology_comparison(prices, prices, [TECH], "value")
    assert len(charts.technology_chart(table).data) == 2


def test_sizing_chart_has_two_lines(prices):
    sizing = an.sizing_analysis(prices, prices, TECH, [1, 2], "value", last_days=10)
    assert len(charts.sizing_chart(sizing).data) == 2


def test_price_heatmap_labels_months(prices):
    fig = charts.price_heatmap(an.price_by_hour_and_month(prices), float(prices.mean()))
    assert list(fig.data[0].x) == ["Jan", "Feb"]
