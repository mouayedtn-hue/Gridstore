"""Everything the output tabs need, bundled in one object so tab functions have a single parameter."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..data import DataReport
from ..services.analysis import StrategyComparison
from ..storage import Storage
from .settings import ForecastSettings, MarketSelection, Period, StorageSettings


@dataclass(frozen=True)
class AnalysisContext:
    market: MarketSelection
    report: DataReport             # data-quality summary
    forecast_settings: ForecastSettings
    storage: StorageSettings
    period: Period
    actual: pd.Series                  # real prices in the chosen period
    forecasts: pd.DataFrame            # all forecast columns in the chosen period
    comparison: StrategyComparison

    @property
    def data(self) -> pd.DataFrame:
        return self.market.data

    @property
    def primary(self) -> Storage:
        return self.storage.primary

    @property
    def model_key(self) -> str:
        return self.forecast_settings.model_key

    @property
    def model_forecast(self) -> pd.Series:
        return self.forecasts[self.model_key]
