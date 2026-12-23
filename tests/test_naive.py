import pandas as pd

from gridstore.data import synthetic_market
from gridstore.forecast.naive import naive_forecasts, naive_weekday

PRICE = synthetic_market(days=21, seed=1)["price"]


def test_weekday_benchmark_copies_yesterday_midweek_and_last_week_otherwise():
    naive = naive_weekday(PRICE)
    wednesday, sunday, monday = (pd.Timestamp(t) for t in ("2023-01-11 10:00", "2023-01-15 10:00", "2023-01-16 10:00"))
    assert naive[wednesday] == PRICE[wednesday - pd.Timedelta(hours=24)]
    assert naive[sunday] == PRICE[sunday - pd.Timedelta(hours=168)]
    assert naive[monday] == PRICE[monday - pd.Timedelta(hours=168)]


def test_all_naive_forecasts_have_the_expected_columns_and_lags():
    forecasts = naive_forecasts(PRICE)
    assert list(forecasts.columns) == ["naive_day", "naive_week", "naive_weekday"]
    assert forecasts["naive_day"].iloc[30] == PRICE.iloc[6] and forecasts["naive_week"].iloc[200] == PRICE.iloc[32]
    assert forecasts["naive_week"].iloc[:168].isna().all()
