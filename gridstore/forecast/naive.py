"""Naive benchmarks: copy a past price. A forecast only has value if it beats them."""
from __future__ import annotations

import numpy as np
import pandas as pd

HOURS_PER_DAY, HOURS_PER_WEEK = 24, 168


def naive_weekday(price: pd.Series) -> pd.Series:
    """Standard benchmark from the literature: Tue-Fri copy yesterday, Sat/Sun/Mon copy last week."""
    day_of_week = price.index.day_of_week
    copy_yesterday = (day_of_week >= 1) & (day_of_week <= 4)
    return pd.Series(np.where(copy_yesterday, price.shift(HOURS_PER_DAY), price.shift(HOURS_PER_WEEK)),
                     index=price.index)


def naive_forecasts(price: pd.Series) -> pd.DataFrame:
    """All three naive forecasts: same hour yesterday, same hour last week, and the weekday benchmark."""
    return pd.DataFrame({"naive_day": price.shift(HOURS_PER_DAY), "naive_week": price.shift(HOURS_PER_WEEK),
                         "naive_weekday": naive_weekday(price)})
