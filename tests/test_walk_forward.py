import numpy as np
import pandas as pd
import pytest

from gridstore.data import synthetic_market
from gridstore.forecast import ML_MODELS, build_features, walk_forward
from gridstore.forecast.walk_forward import _predict_block


def test_all_ml_models_are_trained_by_default():
    forecast = walk_forward(synthetic_market(days=200, seed=4), min_train_days=100, retrain_days=30)
    assert {"naive_weekday", *ML_MODELS} <= set(forecast.columns) and forecast["hgb_resid"].notna().any()


def test_only_requested_models_are_trained():
    forecast = walk_forward(synthetic_market(days=200, seed=4), min_train_days=100, models=("hgb",))
    assert "hgb" in forecast and "hgb_resid" not in forecast


def test_without_ml_models_only_naive_forecasts_are_returned():
    forecast = walk_forward(synthetic_market(days=120, seed=4), min_train_days=60, models=())
    assert set(forecast.columns) == {"naive_day", "naive_week", "naive_weekday"}


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="magic"):
        walk_forward(synthetic_market(days=120, seed=4), models=("magic",))


def test_gaps_in_the_data_are_survived():
    gap = pd.date_range("2023-03-01 02:00", periods=5, freq="h")
    table = synthetic_market(days=150, seed=5).drop(index=gap)
    assert walk_forward(table, min_train_days=90, models=())["naive_weekday"].notna().any()


def test_nothing_is_predicted_before_the_training_period_ends():
    table = synthetic_market(days=150, seed=5)
    assert walk_forward(table, min_train_days=90, models=()).index[0] == table.index[0] + pd.Timedelta(days=90)


def test_ml_forecast_beats_the_naive_one_on_the_synthetic_market():
    table = synthetic_market(days=300, seed=4)
    forecast = walk_forward(table, min_train_days=150, models=("hgb_resid",))
    actual = table["price"].reindex(forecast.index)

    def mean_error(column):
        return (forecast[column] - actual).abs().mean()

    assert mean_error("hgb_resid") < mean_error("naive_weekday")


def test_predict_block_fills_only_the_test_rows_of_the_requested_models():
    table = synthetic_market(days=60, seed=1)
    features, price = build_features(table), table["price"]
    reference = features["ref"]
    out = pd.DataFrame({"hgb": np.nan, "hgb_resid": np.nan}, index=table.index)
    train = (table.index < "2023-02-15") & features["lag_168"].notna().values
    test = ((table.index >= "2023-02-15") & (table.index < "2023-02-20"))
    _predict_block(out, ("hgb",), features, price, reference, train, test)
    assert out.loc[test, "hgb"].notna().all() and out.loc[~test, "hgb"].isna().all() and out["hgb_resid"].isna().all()
