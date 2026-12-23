"""A short data-quality summary, shown in the Data tab."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class DataReport:
    start: pd.Timestamp
    end: pd.Timestamp
    days: float                  # length of the period, including missing hours
    hours: int                   # hours that are present
    expected_hours: int
    missing_hours: int
    mean_price: float
    std_price: float
    min_price: float
    max_price: float
    negative_share: float        # share of hours with a negative price
    features: list[str]          # columns besides 'price'


def data_report(table: pd.DataFrame) -> DataReport:
    index, price = table.index, table["price"]
    expected = int((index[-1] - index[0]).total_seconds() // 3600) + 1
    return DataReport(
        start=index[0], end=index[-1], days=expected / 24, hours=len(table), expected_hours=expected,
        missing_hours=expected - len(table), mean_price=float(price.mean()), std_price=float(price.std()),
        min_price=float(price.min()), max_price=float(price.max()), negative_share=float((price < 0).mean()),
        features=[name for name in table.columns if name != "price"])
