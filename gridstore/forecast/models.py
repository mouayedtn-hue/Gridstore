"""Names of the forecast methods and the machine-learning model itself."""
from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingRegressor

ML_MODELS = ("hgb_resid", "hgb")         # trained models; all others are simple copies of past prices

MODELS = {
    "hgb_resid": "ML correction of the naive benchmark",
    "hgb": "Gradient boosting (direct)",
    "naive_weekday": "Naive benchmark (yesterday Tue-Fri, last week Sat-Mon)",
    "naive_day": "Naive: same hour yesterday",
    "naive_week": "Naive: same hour last week",
}


def new_model() -> HistGradientBoostingRegressor:
    # 150 rounds with learning rate 0.1 is as accurate as 300 with 0.05 on our tests, but twice as fast
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.1, max_leaf_nodes=24,
                                         min_samples_leaf=40, l2_regularization=1.0, random_state=0)
