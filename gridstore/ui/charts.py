"""Plotly figures. Every function takes plain tables and returns a figure; none of them touches Streamlit,
so they can be tested without a browser."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..forecast import MODELS
from ..services.analysis import STRATEGIES, cumulative_revenue, monthly_revenue
from .theme import AMBER, BLUE, COLOR, GREY, INK, LABEL, TEAL

HOURS_PER_WEEK = 168
HOURS_PER_DAY = 24


def _legend_below(distance: float = 0.2) -> dict:
    return dict(orientation="h", y=-distance)


def cumulative_revenue_chart(simulations: dict[str, pd.DataFrame]) -> go.Figure:
    fig = go.Figure()
    for key in STRATEGIES:
        total = cumulative_revenue(simulations[key])
        fig.add_trace(go.Scatter(x=total.index, y=total.values, name=LABEL[key],
                                 line=dict(color=COLOR[key], width=3 if key == "model" else 2)))
    fig.update_layout(height=380, plot_bgcolor="white", yaxis_title="Cumulative revenue (€)", margin=dict(t=30),
                      title="Money earned over time", legend=_legend_below(0.15))
    return fig


def monthly_revenue_chart(simulations: dict[str, pd.DataFrame]) -> go.Figure:
    monthly = monthly_revenue(simulations)
    fig = go.Figure()
    for key in STRATEGIES:
        fig.add_bar(x=monthly.index.strftime("%b %Y"), y=monthly[key], name=LABEL[key], marker_color=COLOR[key])
    fig.update_layout(barmode="group", height=340, plot_bgcolor="white", yaxis_title="€ per month", margin=dict(t=30),
                      title="Revenue per month (first and last month may be partial)", legend=_legend_below())
    return fig


def daily_schedule_chart(day: pd.DataFrame, energy_mwh: float) -> go.Figure:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.45, 0.3, 0.25], vertical_spacing=0.06,
                        subplot_titles=("Price (€/MWh)", "Power (MW): below zero = charging, above = discharging",
                                        "Charge level (%)"))
    fig.add_trace(go.Scatter(x=day.index, y=day["price"], name="Actual price", line=dict(color=INK, width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=day.index, y=day["forecast"], name="Forecast", line=dict(color=AMBER, dash="dot")), 1, 1)
    fig.add_trace(go.Bar(x=day.index, y=-day["charge_mw"], name="Charging", marker_color=BLUE), 2, 1)
    fig.add_trace(go.Bar(x=day.index, y=day["discharge_mw"], name="Discharging", marker_color=TEAL), 2, 1)
    fig.add_trace(go.Scatter(x=day.index, y=day["soc_mwh"] / energy_mwh * 100, name="Charge level",
                             fill="tozeroy", line=dict(color=TEAL)), 3, 1)
    fig.update_layout(height=620, barmode="relative", margin=dict(t=40, b=10), legend=_legend_below(0.08),
                      plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)")
    fig.update_yaxes(range=[0, 100], row=3, col=1)
    return fig


def forecast_week_chart(actual: pd.Series, forecasts: pd.DataFrame, model_key: str, first_day: int) -> go.Figure:
    """Actual prices and two forecasts for the 7 days that start `first_day` days after the first day."""
    rows = slice(first_day * HOURS_PER_DAY, first_day * HOURS_PER_DAY + HOURS_PER_WEEK)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=actual.index[rows], y=actual.values[rows], name="Actual", line=dict(color=INK, width=2)))
    for column, colour in [("naive_weekday", GREY), (model_key, AMBER)]:
        fig.add_trace(go.Scatter(x=forecasts.index[rows], y=forecasts[column].values[rows], name=MODELS[column],
                                 line=dict(color=colour)))
    fig.update_layout(height=380, plot_bgcolor="white", margin=dict(t=20), yaxis_title="€/MWh",
                      legend=_legend_below())
    return fig


def hourly_error_chart(error_by_hour: pd.Series) -> go.Figure:
    fig = go.Figure(go.Bar(x=error_by_hour.index, y=error_by_hour.values, marker_color=TEAL))
    fig.update_layout(height=280, title="Average error by hour of day (selected model)", plot_bgcolor="white",
                      xaxis_title="Hour", yaxis_title="MAE €/MWh", margin=dict(t=50))
    return fig


def technology_chart(comparison: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=comparison.index, y=comparison["Max € / MW-year"], name=LABEL["perfect"], marker_color=GREY)
    fig.add_bar(x=comparison.index, y=comparison["Forecast € / MW-year"], name=LABEL["model"], marker_color=TEAL)
    fig.update_layout(barmode="group", height=360, plot_bgcolor="white", yaxis_title="€ per MW per year",
                      margin=dict(t=20), legend=_legend_below())
    return fig


def sizing_chart(sizing: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sizing.index, y=sizing["Perfect foresight"], name=LABEL["perfect"],
                             line=dict(color=GREY), mode="lines+markers"))
    fig.add_trace(go.Scatter(x=sizing.index, y=sizing["Selected forecast"], name=LABEL["model"],
                             line=dict(color=TEAL, width=3), mode="lines+markers"))
    fig.update_layout(height=360, plot_bgcolor="white", xaxis_title="Duration at full power (h)",
                      yaxis_title="€ per MW-year", margin=dict(t=20), legend=_legend_below(0.25))
    return fig


def price_heatmap(by_hour_and_month: pd.DataFrame, mean_price: float) -> go.Figure:
    month_names = [pd.Timestamp(2000, month, 1).strftime("%b") for month in by_hour_and_month.columns]
    fig = go.Figure(go.Heatmap(z=by_hour_and_month.values, x=month_names, y=by_hour_and_month.index,
                               colorscale=[[0, BLUE], [0.5, "#F2F5F7"], [1, AMBER]], zmid=mean_price,
                               colorbar=dict(title="€/MWh")))
    fig.update_layout(height=420, title="Average price by hour of day and month (the shape the storage earns from)",
                      yaxis_title="Hour of day", margin=dict(t=50))
    return fig
