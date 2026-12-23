"""Plain data objects that carry the user's choices from the sidebar to the rest of the app."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import pandas as pd

from ..forecast import ML_MODELS
from ..storage import Storage


@dataclass(frozen=True)
class MarketSelection:
    data: pd.DataFrame
    attribution: str
    weather_warning: str = ""          # filled when the weather download failed and the app continues without it


@dataclass(frozen=True)
class ForecastSettings:
    model_key: str
    min_train_days: int
    retrain_days: int

    @property
    def models_to_train(self) -> tuple[str, ...]:
        """Only the chosen model is trained, and only if it is a machine-learning model."""
        return (self.model_key,) if self.model_key in ML_MODELS else ()


@dataclass(frozen=True)
class StorageSettings:
    technologies: list[str]
    primary_name: str
    primary: Storage                    # the technology with the user's customised values
    power_mw: float
    max_cycles_per_day: float | None
    end_rule: str


@dataclass(frozen=True)
class Period:
    first: dt.date
    last: dt.date
