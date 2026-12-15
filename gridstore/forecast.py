"""Day-ahead price forecasting with leak-free walk-forward evaluation.

Rule that prevents information leakage: a forecast for hour t may only use prices
up to t-24 (yesterday's value for the same hour is known when you bid). Weather/load/
renewable inputs are used as *forecasts* known the day before.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from .data import EXOG

try:                                    # optional: German public holidays
    import holidays as _holidays
except ImportError:                     # pragma: no cover
    _holidays = None

MODELS = {
    "hgb_resid": "ML correction of the naive benchmark",
    "hgb": "Gradient boosting (direct)",
    "naive_weekday": "Naive benchmark (yesterday Tue-Fri, last week Sat-Mon)",
    "naive_day": "Naive: same hour yesterday",
    "naive_week": "Naive: same hour last week",
}


def _naive_weekday(df: pd.DataFrame) -> pd.Series:
    """Standard benchmark from the literature: Tue-Fri copy yesterday, Sat/Sun/Mon copy last week."""
    p, dow = df["price"], df.index.dayofweek
    return pd.Series(np.where((dow >= 1) & (dow <= 4), p.shift(24), p.shift(168)), index=df.index)


def _holiday_flag(idx: pd.DatetimeIndex) -> np.ndarray:
    if _holidays is None:
        return np.zeros(len(idx), dtype=int)
    cal = _holidays.country_holidays("DE", subdiv="NW", years=range(idx.year.min(), idx.year.max() + 1))
    return np.array([d in cal for d in idx.date], dtype=int)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features for hour t. Price-based ones only use values from t-24 or earlier."""
    p = df["price"]
    f = pd.DataFrame(index=df.index)
    for lag in (24, 48, 168):
        f[f"lag_{lag}"] = p.shift(lag)
    past = p.shift(24)
    f["prev24_mean"], f["prev24_min"] = past.rolling(24).mean(), past.rolling(24).min()
    f["prev24_max"], f["prev24_std"] = past.rolling(24).max(), past.rolling(24).std()
    f["prev168_mean"] = past.rolling(168).mean()
    f["ref"] = _naive_weekday(df)
    f["hour"], f["dow"] = df.index.hour, df.index.dayofweek
    f["weekend"] = (f["dow"] >= 5).astype(int)
    f["holiday"] = _holiday_flag(df.index)
    doy = df.index.dayofyear.values
    f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    for c in df.columns:
        if c in EXOG or c.startswith("wx_"):
            f[c] = df[c]
    if "wx_wind" in df:
        f["wx_wind3"] = df["wx_wind"] ** 3            # wind power grows with speed cubed
    if all(c in df for c in EXOG):
        f["residual_fc"] = df["load_fc"] - df["wind_fc"] - df["solar_fc"]
    return f


def _new_model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=24,
                                         min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def walk_forward(df: pd.DataFrame, min_train_days: int = 180, retrain_days: int = 30) -> pd.DataFrame:
    """Predict every hour after `min_train_days`, retraining on an expanding window."""
    df = df.asfreq("h")                                   # gaps become NaN rows, keeps shifts correct
    feats, y = build_features(df), df["price"]
    ref = feats["ref"]
    out = pd.DataFrame(index=df.index)
    out["naive_day"], out["naive_week"], out["naive_weekday"] = y.shift(24), y.shift(168), ref
    out["hgb"] = np.nan
    out["hgb_resid"] = np.nan
    ok = (y.notna() & feats["lag_168"].notna() & ref.notna()).values
    start = df.index[0] + pd.Timedelta(days=min_train_days)
    block, t = pd.Timedelta(days=retrain_days), start
    while t < df.index[-1]:
        train = (df.index < t) & ok
        test = (df.index >= t) & (df.index < t + block)
        if train.sum() > 500 and test.any():
            X = feats[train]
            out.loc[test, "hgb"] = _new_model().fit(X, y[train]).predict(feats[test])
            out.loc[test, "hgb_resid"] = _new_model().fit(X, y[train] - ref[train]).predict(feats[test]) + ref[test]
        t += block
    return out[out.index >= start]


def _shape_corr(actual: pd.Series, pred: pd.Series) -> float:
    """Average per-day rank correlation: does the forecast put the cheap/expensive hours in the right order?"""
    d = pd.DataFrame({"a": actual, "p": pred}).dropna()
    cs = [g["a"].corr(g["p"], method="spearman") for _, g in d.groupby(d.index.normalize()) if len(g) == 24]
    return float(np.nanmean(cs)) if cs else float("nan")


def metrics(actual: pd.Series, preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    a = actual.reindex(preds.index)
    for c in preds:
        e = (preds[c] - a).dropna()
        if e.empty:
            continue
        rows.append({"model": MODELS.get(c, c), "MAE (€/MWh)": e.abs().mean(),
                     "RMSE (€/MWh)": float(np.sqrt((e ** 2).mean())),
                     "Daily shape correlation": _shape_corr(a, preds[c]), "hours": len(e)})
    return pd.DataFrame(rows).set_index("model")
