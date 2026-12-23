import pandas as pd
import pytest

from gridstore.data import data_report, synthetic_market


def test_report_counts_missing_hours():
    table = synthetic_market(days=3, seed=1).drop(index=pd.date_range("2023-01-02 05:00", periods=2, freq="h"))
    report = data_report(table)
    assert (report.hours, report.expected_hours, report.missing_hours) == (70, 72, 2) and report.days == 3


def test_report_describes_the_prices():
    table = pd.DataFrame({"price": [-10.0, 10.0, 30.0, 50.0]}, index=pd.date_range("2024-01-01", periods=4, freq="h"))
    report = data_report(table)
    assert report.mean_price == pytest.approx(20.0) and report.min_price == -10 and report.max_price == 50
    assert report.negative_share == 0.25 and report.start == table.index[0] and report.end == table.index[-1]


def test_report_lists_columns_besides_price():
    assert data_report(synthetic_market(days=2)).features == ["load_fc", "wind_fc", "solar_fc"]
    assert data_report(synthetic_market(days=2)[["price"]]).features == []
