import numpy as np
import pandas as pd
import pytest

from gridstore.data import synthetic_market
from gridstore.forecast import metrics
from gridstore.forecast.evaluation import daily_shape_correlation

PRICE = synthetic_market(days=10, seed=1)["price"]


def test_shape_correlation_is_one_for_a_perfect_and_minus_one_for_an_upside_down_forecast():
    assert daily_shape_correlation(PRICE, PRICE) == pytest.approx(1.0)
    assert daily_shape_correlation(PRICE, -PRICE) == pytest.approx(-1.0)


def test_shape_correlation_ignores_a_constant_offset():
    assert daily_shape_correlation(PRICE, PRICE + 100) == pytest.approx(1.0)


def test_shape_correlation_without_a_complete_day_is_nan():
    assert np.isnan(daily_shape_correlation(PRICE.iloc[:10], PRICE.iloc[:10]))


def test_metrics_of_a_perfect_forecast_are_zero_error():
    table = metrics(PRICE, pd.DataFrame({"naive_day": PRICE}))
    assert table["MAE (€/MWh)"].iloc[0] == 0 and table["hours"].iloc[0] == len(PRICE)
    assert table.index[0] == "Naive: same hour yesterday"


def test_metrics_rmse_is_at_least_as_big_as_mae():
    table = metrics(PRICE, pd.DataFrame({"hgb": PRICE + np.tile([1.0, 5.0], len(PRICE) // 2)}))
    assert table["RMSE (€/MWh)"].iloc[0] >= table["MAE (€/MWh)"].iloc[0] == pytest.approx(3.0)


def test_metrics_skip_forecasts_without_any_value():
    table = metrics(PRICE, pd.DataFrame({"hgb": PRICE, "hgb_resid": np.nan}))
    assert list(table.index) == ["Gradient boosting (direct)"]


def test_unknown_column_names_are_shown_as_they_are():
    assert metrics(PRICE, pd.DataFrame({"my_model": PRICE})).index[0] == "my_model"


# ---- same hours for every model, no warnings ----
def test_shape_correlation_of_a_constant_day_is_nan_without_warnings(recwarn):
    constant = pd.Series(50.0, index=PRICE.index)
    assert np.isnan(daily_shape_correlation(constant, PRICE))
    assert np.isnan(daily_shape_correlation(PRICE, constant))
    assert len(recwarn) == 0


def test_metrics_compare_all_models_on_the_same_hours():
    late_starter = PRICE + 1.0
    late_starter.iloc[:48] = np.nan                       # this model has no forecast for the first two days
    table = metrics(PRICE, pd.DataFrame({"naive_day": PRICE + 1.0, "hgb": late_starter}))
    assert table["hours"].tolist() == [len(PRICE) - 48] * 2


def test_metrics_without_any_forecast_value_return_an_empty_table_with_columns():
    table = metrics(PRICE, pd.DataFrame({"hgb": np.nan}, index=PRICE.index))
    assert table.empty and "MAE (€/MWh)" in table.columns
