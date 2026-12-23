import pandas as pd

from gridstore.data import synthetic_market
from gridstore.forecast import build_features
from gridstore.forecast.features import (
    _calendar_features,
    _external_features,
    _lag_features,
    _rolling_features,
    holiday_flag,
)

TABLE = synthetic_market(days=30, seed=1)


def test_no_leakage_in_features():
    t = 400
    before = build_features(TABLE).iloc[t]
    changed = TABLE.copy()
    changed.iloc[t - 23:, changed.columns.get_loc("price")] = 999.0     # change prices from t-23 on
    pd.testing.assert_series_equal(before, build_features(changed).iloc[t])


def test_build_features_combines_all_groups_in_a_fixed_order():
    columns = list(build_features(TABLE).columns)
    assert columns[:3] == ["lag_24", "lag_48", "lag_168"] and "ref" in columns and "hour" in columns
    assert columns[-1] == "residual_fc" and len(columns) == len(set(columns))


def test_lag_features_are_shifted_prices():
    lags = _lag_features(TABLE["price"])
    assert lags["lag_24"].iloc[100] == TABLE["price"].iloc[76]
    assert lags["lag_168"].iloc[200] == TABLE["price"].iloc[32]


def test_rolling_features_only_use_prices_known_24_hours_earlier():
    rolling = _rolling_features(TABLE["price"])
    window = TABLE["price"].iloc[200 - 24 - 23: 200 - 24 + 1]           # the 24 hours that end at t-24
    assert rolling["prev24_mean"].iloc[200] == window.mean() and rolling["prev24_max"].iloc[200] == window.max()
    assert list(rolling.columns) == ["prev24_mean", "prev24_min", "prev24_max", "prev24_std", "prev168_mean"]


def test_calendar_features_describe_time_of_day_week_and_year():
    index = pd.DatetimeIndex(["2024-01-06 05:00", "2024-01-08 17:00"])       # Saturday, Monday
    calendar = _calendar_features(index)
    assert calendar["hour"].tolist() == [5, 17] and calendar["dow"].tolist() == [5, 0]
    assert calendar["weekend"].tolist() == [1, 0] and calendar["doy_sin"].between(-1, 1).all()


def test_holiday_flag_marks_new_year_but_not_the_day_after():
    flags = holiday_flag(pd.date_range("2024-01-01", periods=48, freq="h"))
    assert flags[:24].all() and not flags[24:].any()


def test_external_features_keep_forecast_and_weather_columns_and_derive_two_more():
    table = TABLE.copy()
    table["wx_wind"] = 5.0
    table["other"] = 1.0
    features = _external_features(table)
    assert "other" not in features and features["wx_wind3"].iloc[0] == 125.0
    assert features["residual_fc"].iloc[0] == table["load_fc"].iloc[0] - table["wind_fc"].iloc[0] - table["solar_fc"].iloc[0]


def test_external_features_of_a_price_only_table_are_empty():
    assert _external_features(TABLE[["price"]]).shape == (len(TABLE), 0)
