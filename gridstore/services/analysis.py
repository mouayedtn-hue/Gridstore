"""Business logic of the app, free of any GUI code: what is a forecast worth, which technology
earns most, how long should the storage be.

The GUI can pass its own cached `simulate` function; the default is the plain `run_strategy`.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..optimization import RevenueSummary, complete_day_dates, run_strategy, summarize
from ..storage import Storage

Simulate = Callable[[pd.Series, pd.Series, Storage, str], pd.DataFrame]
STRATEGIES = ("perfect", "model", "naive")
HOURS_PER_DAY = 24
DAYS_PER_YEAR = 365


@dataclass(frozen=True)
class StrategyComparison:
    """The same storage run with perfect foresight, with the selected forecast and with the naive benchmark."""
    tech: Storage
    simulations: dict[str, pd.DataFrame]
    summaries: dict[str, RevenueSummary]

    @property
    def days(self) -> float:
        return max(len(self.simulations["model"]) / HOURS_PER_DAY, 1)

    @property
    def capture_share(self) -> float:
        """Share of the theoretical maximum that the selected forecast earns."""
        perfect = self.summaries["perfect"].total_eur
        return self.summaries["model"].total_eur / perfect if perfect > 0 else float("nan")

    @property
    def gain_eur(self) -> float:
        """Extra money of the selected forecast compared with the naive benchmark."""
        return self.summaries["model"].total_eur - self.summaries["naive"].total_eur

    @property
    def gain_eur_per_mw_year(self) -> float:
        return self.gain_eur / self.tech.power_mw * DAYS_PER_YEAR / self.days


def restrict_to_common_days(actual: pd.Series, plans: dict[str, pd.Series]) -> tuple[pd.Series, dict[str, pd.Series]]:
    """Keep only the days that are complete (24 hours, no gaps) for the real prices and for EVERY forecast.

    Without this, a forecast with a gap would be simulated on fewer days than the others, and the revenues
    of the strategies could not be compared.
    """
    common = None
    for plan in plans.values():
        days = complete_day_dates(actual, plan)
        common = days if common is None else common.intersection(days)
    if common is None:
        return actual, plans
    keep = actual.index.normalize().isin(common)
    return actual[keep], {name: plan.reindex(actual.index)[keep] for name, plan in plans.items()}


def compare_strategies(actual: pd.Series, model_forecast: pd.Series, naive_forecast: pd.Series, tech: Storage,
                       end_rule: str, simulate: Simulate = run_strategy) -> StrategyComparison:
    """Simulate perfect foresight, the model forecast and the naive forecast on exactly the same days."""
    actual, plans = restrict_to_common_days(actual, {"perfect": actual, "model": model_forecast, "naive": naive_forecast})
    simulations = {name: simulate(actual, plan, tech, end_rule) for name, plan in plans.items()}
    summaries = {name: summarize(sim, tech) for name, sim in simulations.items()}
    return StrategyComparison(tech, simulations, summaries)


def summary_table(comparison: StrategyComparison) -> pd.DataFrame:
    """One row per strategy: total revenue, revenue per MW-year, cycles per year."""
    return pd.DataFrame({name: dataclasses.asdict(s) for name, s in comparison.summaries.items()}).T


def cumulative_revenue(simulation: pd.DataFrame) -> pd.Series:
    """Money earned so far, one value per day."""
    return simulation["revenue"].resample("D").sum().cumsum()


def monthly_revenue(simulations: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Revenue per calendar month, one column per strategy."""
    return pd.DataFrame({name: sim["revenue"].resample("MS").sum() for name, sim in simulations.items()})


def adapt_technology(preset: Storage, power_mw: float, max_cycles_per_day: float | None) -> Storage:
    """Give a preset the user's power rating and cycle limit; everything else stays as in the preset."""
    return dataclasses.replace(preset, power_mw=power_mw, max_cycles_per_day=max_cycles_per_day)


def technology_comparison(actual: pd.Series, forecast: pd.Series, techs: list[Storage], end_rule: str,
                          simulate: Simulate = run_strategy) -> pd.DataFrame:
    """One row per technology: revenue with perfect foresight and with the forecast, and how much is captured."""
    actual, plans = restrict_to_common_days(actual, {"forecast": forecast})
    forecast = plans["forecast"]
    rows = []
    for tech in techs:
        perfect = summarize(simulate(actual, actual, tech, end_rule), tech)
        planned = summarize(simulate(actual, forecast, tech, end_rule), tech)
        captured = planned.eur_per_mw_year / perfect.eur_per_mw_year if perfect.eur_per_mw_year > 0 else np.nan
        rows.append({"Technology": tech.name, "Duration (h)": tech.duration_h, "Round-trip eff.": tech.round_trip_eff,
                     "Max € / MW-year": perfect.eur_per_mw_year, "Forecast € / MW-year": planned.eur_per_mw_year,
                     "Captured": captured, "Full cycles / year": planned.full_cycles_per_year})
    return pd.DataFrame(rows).set_index("Technology")


def sizing_analysis(actual: pd.Series, forecast: pd.Series, tech: Storage, durations_h: list[float], end_rule: str,
                    simulate: Simulate = run_strategy, last_days: int = 180) -> pd.DataFrame:
    """Revenue per MW-year for several storage durations, using the last `last_days` days."""
    actual, plans = restrict_to_common_days(actual, {"forecast": forecast})
    forecast = plans["forecast"]
    recent = actual.index > actual.index[-1] - pd.Timedelta(days=last_days)
    actual_recent, forecast_recent = actual[recent], forecast[recent]
    rows = []
    for hours in durations_h:
        variant = dataclasses.replace(tech, duration_h=float(hours))
        rows.append({"Duration (h)": hours,
                     "Perfect foresight": _eur_per_mw_year(simulate, actual_recent, actual_recent, variant, end_rule),
                     "Selected forecast": _eur_per_mw_year(simulate, actual_recent, forecast_recent, variant, end_rule)})
    return pd.DataFrame(rows).set_index("Duration (h)")


def _eur_per_mw_year(simulate: Simulate, actual: pd.Series, plan: pd.Series, tech: Storage, end_rule: str) -> float:
    return summarize(simulate(actual, plan, tech, end_rule), tech).eur_per_mw_year


def extra_revenue_per_extra_hour(sizing: pd.DataFrame) -> pd.Series:
    """Marginal value of one more hour of storage duration (falls with duration: diminishing returns)."""
    revenue = sizing["Selected forecast"]
    return revenue.diff() / pd.Series(sizing.index, index=sizing.index).diff()


def mean_abs_error_by_hour(actual: pd.Series, forecast: pd.Series) -> pd.Series:
    """Average absolute forecast error for each hour of the day (0..23)."""
    return (forecast - actual).abs().groupby(actual.index.hour).mean()


def price_by_hour_and_month(prices: pd.Series) -> pd.DataFrame:
    """Average price: rows are hours of the day, columns are months."""
    return prices.groupby([prices.index.hour, prices.index.month]).mean().unstack()


def rows_of_day(table: pd.DataFrame, day) -> pd.DataFrame:
    """The rows of a time-indexed table that belong to one calendar day (a datetime.date)."""
    return table[table.index.date == day]
