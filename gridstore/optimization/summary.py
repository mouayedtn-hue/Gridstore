"""Turn a simulated schedule into a few comparable numbers."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..storage import Storage

HOURS_PER_DAY = 24
DAYS_PER_YEAR = 365


@dataclass(frozen=True)
class RevenueSummary:
    total_eur: float
    eur_per_mw_year: float
    full_cycles_per_year: float


def summarize(simulation: pd.DataFrame, tech: Storage) -> RevenueSummary:
    """Total revenue, revenue per MW and year, and full charge/discharge cycles per year."""
    days = max(len(simulation) / HOURS_PER_DAY, 1e-9)
    total = float(simulation["revenue"].sum())
    cycles = float(simulation["discharge_mw"].sum() / tech.energy_mwh * DAYS_PER_YEAR / days)
    return RevenueSummary(total, total / tech.power_mw * DAYS_PER_YEAR / days, cycles)
