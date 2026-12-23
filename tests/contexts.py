"""Builds one complete AnalysisContext (small and fast) for tests of the screens."""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from gridstore.data import data_report, synthetic_market
from gridstore.forecast import walk_forward
from gridstore.optimization import RevenueSummary
from gridstore.services.analysis import StrategyComparison, compare_strategies
from gridstore.storage import PRESETS
from gridstore.ui.context import AnalysisContext
from gridstore.ui.settings import ForecastSettings, MarketSelection, Period, StorageSettings


@lru_cache(maxsize=1)
def build_context() -> AnalysisContext:
    market = MarketSelection(synthetic_market(days=300, seed=1), "Prices: test attribution")
    forecasts = walk_forward(market.data, min_train_days=120, models=("hgb_resid",))
    actual = market.data["price"].asfreq("h").loc[forecasts.index]
    tech = PRESETS["Lithium-ion battery"]
    comparison = compare_strategies(actual, forecasts["hgb_resid"], forecasts["naive_weekday"], tech, "value")
    storage = StorageSettings([tech.name, "Pumped hydro"], tech.name, tech, 1.0, None, "value")
    period = Period(forecasts.index[0].date(), forecasts.index[-1].date())
    return AnalysisContext(market, data_report(market.data), ForecastSettings("hgb_resid", 120, 30), storage, period,
                           actual, forecasts, comparison)


def fake_comparison(perfect=1000.0, model=800.0, naive=600.0, days=10) -> StrategyComparison:
    """A StrategyComparison with chosen totals, for tests of texts and figures."""
    rows = pd.DataFrame({"revenue": [0.0] * (24 * days)})

    def summary(total):
        return RevenueSummary(total, total, 0.0)

    return StrategyComparison(PRESETS["Lithium-ion battery"], {"model": rows},
                              {"perfect": summary(perfect), "model": summary(model), "naive": summary(naive)})
