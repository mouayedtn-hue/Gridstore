"""How good is a forecast? Error sizes and whether the shape of the day is right."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import MODELS

HOURS_PER_DAY = 24


def daily_shape_correlation(actual: pd.Series, predicted: pd.Series) -> float:
    """Average per-day rank correlation: does the forecast put the cheap and expensive hours in the right order?

    Days with fewer than 24 hours, and days on which either series is constant, are left out
    (a constant day has no shape to correlate).
    """
    pairs = pd.DataFrame({"a": actual, "p": predicted}).dropna()
    per_day = [day["a"].corr(day["p"], method="spearman")
               for _, day in pairs.groupby(pairs.index.normalize())
               if len(day) == HOURS_PER_DAY and day["a"].nunique() > 1 and day["p"].nunique() > 1]
    return float(np.mean(per_day)) if per_day else float("nan")


def metrics(actual: pd.Series, predictions: pd.DataFrame) -> pd.DataFrame:
    """One row per forecast column: MAE, RMSE, daily shape correlation and the number of hours compared.

    All forecasts are judged on exactly the same hours (those where the real price and every forecast with
    at least one value are known), so a model that starts later is not compared on easier hours.
    Forecast columns without any value are left out.
    """
    predictions = predictions.dropna(axis=1, how="all")
    actual = actual.reindex(predictions.index)
    common_hours = actual.notna() & predictions.notna().all(axis=1)
    actual, predictions = actual[common_hours], predictions[common_hours]
    rows = []
    for column in predictions:
        error = predictions[column] - actual
        rows.append({"model": MODELS.get(column, column), "MAE (€/MWh)": error.abs().mean(),
                     "RMSE (€/MWh)": float(np.sqrt((error ** 2).mean())),
                     "Daily shape correlation": daily_shape_correlation(actual, predictions[column]),
                     "hours": len(error)})
    columns = ["model", "MAE (€/MWh)", "RMSE (€/MWh)", "Daily shape correlation", "hours"]
    return pd.DataFrame(rows, columns=columns).set_index("model")
