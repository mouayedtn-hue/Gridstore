"""Leak-free evaluation: train on the past, predict the next block, move forward, repeat."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import build_features
from .models import ML_MODELS, new_model
from .naive import naive_forecasts

MIN_TRAINING_ROWS = 500


def walk_forward(table: pd.DataFrame, min_train_days: int = 180, retrain_days: int = 30,
                 models: tuple[str, ...] = ML_MODELS) -> pd.DataFrame:
    """Predict every hour after `min_train_days`, retraining on an expanding window.

    Only the models named in `models` are trained (training is the slow part).
    The simple naive forecasts are always included.
    """
    unknown = set(models) - set(ML_MODELS)
    if unknown:
        raise ValueError(f"unknown model(s): {sorted(unknown)}")
    table = table.asfreq("h")                              # gaps become NaN rows, keeps shifts correct
    features, price = build_features(table), table["price"]
    out = naive_forecasts(price)
    reference = out["naive_weekday"]
    for name in models:
        out[name] = np.nan
    usable = (price.notna() & features["lag_168"].notna() & reference.notna()).values
    first_test_day = table.index[0] + pd.Timedelta(days=min_train_days)
    block, block_start = pd.Timedelta(days=retrain_days), first_test_day
    while block_start < table.index[-1]:
        train = (table.index < block_start) & usable
        test = (table.index >= block_start) & (table.index < block_start + block)
        if train.sum() > MIN_TRAINING_ROWS and test.any():
            _predict_block(out, models, features, price, reference, train, test)
        block_start += block
    return out[out.index >= first_test_day]


def _predict_block(out: pd.DataFrame, models: tuple[str, ...], features: pd.DataFrame, price: pd.Series,
                   reference: pd.Series, train: np.ndarray, test: np.ndarray) -> None:
    """Train the requested models on the `train` rows and write their predictions for the `test` rows into `out`."""
    if "hgb" in models:
        out.loc[test, "hgb"] = new_model().fit(features[train], price[train]).predict(features[test])
    if "hgb_resid" in models:
        correction = new_model().fit(features[train], price[train] - reference[train]).predict(features[test])
        out.loc[test, "hgb_resid"] = correction + reference[test]
