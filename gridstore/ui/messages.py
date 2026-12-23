"""The texts and numbers shown above the tabs and in the Data tab, as plain data (no Streamlit)."""
from __future__ import annotations

from dataclasses import dataclass

from ..data import DataReport
from ..services.analysis import StrategyComparison

SHORT_HISTORY_DAYS = 450


@dataclass(frozen=True)
class KeyFigure:
    """One of the four cards at the top of the page."""
    label: str
    value: str
    note: str
    delta: str | None = None


@dataclass(frozen=True)
class Notice:
    """A message box. `level` is a Streamlit method name: 'info', 'warning' or 'success'."""
    level: str
    text: str


def key_figures(comparison: StrategyComparison) -> list[KeyFigure]:
    totals = {name: summary.total_eur for name, summary in comparison.summaries.items()}
    return [
        KeyFigure("Theoretical maximum", f"€{totals['perfect']:,.0f}", "Perfect foresight of prices (impossible)."),
        KeyFigure("With selected forecast", f"€{totals['model']:,.0f}", f"{comparison.capture_share:.0%} of the maximum."),
        KeyFigure("Naive benchmark", f"€{totals['naive']:,.0f}", "Copies yesterday (Tue-Fri) or last week (Sat-Mon)."),
        KeyFigure("Forecast value vs benchmark", f"€{comparison.gain_eur:,.0f}", "Positive means the forecast pays.",
                  f"{comparison.gain_eur_per_mw_year:+,.0f} € per MW-year"),
    ]


def notices(report: DataReport, comparison: StrategyComparison, model_key: str) -> list[Notice]:
    """Hints about short history, missing weather, and whether the selected forecast beats the benchmark."""
    found = []
    if report.days < SHORT_HISTORY_DAYS:
        found.append(Notice("warning", f"Your data covers {report.days:.0f} days. With less than about 15 months the ML "
                                       "model has never seen some seasons (for example a whole summer) and can lose to "
                                       "simple benchmarks. More history usually helps."))
    if not report.features:
        found.append(Notice("info", "The data has prices only. Adding weather (live data or the weather option for "
                                    "uploads) usually improves the forecast."))
    found.append(_verdict(comparison, model_key))
    return found


def _verdict(comparison: StrategyComparison, model_key: str) -> Notice:
    if model_key.startswith("naive"):
        return Notice("info", "You selected a naive method for planning, so the selected forecast and the benchmark "
                              "are nearly the same.")
    if comparison.gain_eur < 0:
        return Notice("warning", f"In this period the selected forecast earns **€{-comparison.gain_eur:,.0f} less** than "
                                 "the naive benchmark. This is a valid result, not an error. Check the *Forecast quality* "
                                 "tab and the notes in *Method & limits* for likely reasons.")
    return Notice("success", f"In this period the selected forecast earns **€{comparison.gain_eur:,.0f} more** than the "
                             f"naive benchmark (€{comparison.gain_eur_per_mw_year:,.0f} per MW-year) and captures "
                             f"{comparison.capture_share:.0%} of the theoretical maximum.")


def data_figures(report: DataReport) -> list[tuple[str, str]]:
    """Label and value of the four small cards in the Data tab."""
    return [("History", f"{report.days:.0f} days"), ("Missing hours", f"{report.missing_hours}"),
            ("Average price", f"€{report.mean_price:.1f}/MWh"), ("Negative-price hours", f"{report.negative_share:.1%}")]


def data_summary_line(report: DataReport) -> str:
    return (f"**Period:** {report.start:%Y-%m-%d} to {report.end:%Y-%m-%d}.  "
            f"**Price range:** €{report.min_price:.0f} to €{report.max_price:.0f}.  "
            f"**Model inputs besides price history:** {', '.join(report.features) or 'none'}.")
