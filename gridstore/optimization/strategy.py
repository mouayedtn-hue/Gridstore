"""Plan every day on a FORECAST, get paid at the ACTUAL prices, carry the charge level to the next day.

End-of-day rule: "value" = leftover energy is worth the day's average forecast price (times the
discharge efficiency); "strict" = end the day at least as full as the simulation started.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..storage import Storage
from .plan import DispatchPlan
from .planner import DayDispatcher

END_RULES = ("value", "strict")
HOURS_PER_DAY = 24
RESULT_COLUMNS = ["price", "forecast", "charge_mw", "discharge_mw", "soc_mwh", "revenue"]


def run_strategy(actual: pd.Series, forecast: pd.Series, tech: Storage, end_rule: str = "value") -> pd.DataFrame:
    """Hourly table with the plan and the revenue. Days with missing hours are skipped."""
    if end_rule not in END_RULES:
        raise ValueError(f"end_rule must be one of {END_RULES}")
    problem = DayDispatcher(tech, HOURS_PER_DAY)
    forecast = forecast.reindex(actual.index)
    soc = tech.soc_start * tech.energy_mwh
    soc_target_at_end = soc
    rows, positions = [], []
    for day_positions in _complete_days(actual, forecast):
        real_prices, forecast_prices = actual.values[day_positions], forecast.values[day_positions]
        plan = _plan_day(problem, forecast_prices, soc, soc_target_at_end, end_rule)
        rows.append(_settle_day(real_prices, forecast_prices, plan, tech))
        positions.append(day_positions)
        soc = plan.soc_mwh[-1]
    if not rows:
        return pd.DataFrame(columns=RESULT_COLUMNS)
    return pd.DataFrame(np.vstack(rows), columns=RESULT_COLUMNS, index=actual.index[np.concatenate(positions)])


def complete_day_dates(actual: pd.Series, forecast: pd.Series) -> pd.DatetimeIndex:
    """Midnight timestamps of the days that `run_strategy` can simulate for this price and forecast."""
    days = [actual.index[positions[0]].normalize() for positions in _complete_days(actual, forecast.reindex(actual.index))]
    return pd.DatetimeIndex(days)


def _complete_days(actual: pd.Series, forecast: pd.Series):
    """Yield the row positions of each day that has 24 hours and no missing price or forecast."""
    for day_positions in actual.groupby(actual.index.normalize()).indices.values():
        is_full_day = len(day_positions) == HOURS_PER_DAY
        if is_full_day and not np.isnan(actual.values[day_positions]).any() \
                and not np.isnan(forecast.values[day_positions]).any():
            yield day_positions


def _plan_day(problem: DayDispatcher, forecast_prices: np.ndarray, soc: float, soc_target: float,
              end_rule: str) -> DispatchPlan:
    if end_rule == "value":
        leftover_value = float(forecast_prices.mean()) * problem.tech.eff_discharge
        return problem.solve(forecast_prices, soc, soc_end_min_mwh=0.0, terminal_value=leftover_value)
    return problem.solve(forecast_prices, soc, soc_end_min_mwh=min(soc_target, soc))


def _settle_day(real_prices: np.ndarray, forecast_prices: np.ndarray, plan: DispatchPlan, tech: Storage) -> np.ndarray:
    """One row per hour: price, forecast, charge, discharge, charge level, revenue at the real price."""
    wear = tech.degradation_eur_per_mwh * (plan.charge_mw + plan.discharge_mw)
    revenue = real_prices * (plan.discharge_mw - plan.charge_mw) - wear
    return np.column_stack([real_prices, forecast_prices, plan.charge_mw, plan.discharge_mw, plan.soc_mwh, revenue])
