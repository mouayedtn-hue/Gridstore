"""Sidebar: every input widget lives here. Each function returns plain settings objects (see settings.py)."""
from __future__ import annotations

import dataclasses
import datetime as dt

import streamlit as st

from .. import __version__
from ..forecast import MODELS
from ..storage import PRESETS
from . import cached
from .market_loading import MarketNotReadyError, live_market, uploaded_market
from .settings import ForecastSettings, MarketSelection, Period, StorageSettings

SOURCE_SYNTHETIC = "Synthetic demo market"
SOURCE_LIVE = "Live data (Energy-Charts + Open-Meteo)"
SOURCE_UPLOAD = "Upload CSV (SMARD or own)"
MODEL_CHOICES = ["hgb_resid", "hgb", "naive_weekday", "naive_day", "naive_week"]
END_RULES = {"Value leftover energy (recommended)": "value", "Return to starting charge": "strict"}
WEATHER_FAILURES_KEY = "weather_failures"
sidebar = st.sidebar


# ---------------- 1. market data ----------------
def choose_market_data() -> MarketSelection:
    sidebar.caption(f"GridStore v{__version__}")
    sidebar.header("1. Market data")
    source = sidebar.radio("Source", [SOURCE_SYNTHETIC, SOURCE_LIVE, SOURCE_UPLOAD])
    if source == SOURCE_SYNTHETIC:
        return _synthetic_market()
    try:
        selection = _live_market() if source == SOURCE_LIVE else _uploaded_market()
    except MarketNotReadyError as problem:
        _stop_with(problem.level, problem.message)
    if selection.weather_warning:
        sidebar.warning(selection.weather_warning)
    return selection


def _synthetic_market() -> MarketSelection:
    days = sidebar.slider("History length (days)", 300, 900, 540, 30)
    seed = sidebar.number_input("Random seed", 0, 999, 0)
    with sidebar.expander("Weather & market scenario"):
        wind = st.slider("Wind capacity ×", 0.3, 2.5, 1.0, 0.1)
        solar = st.slider("Solar capacity ×", 0.3, 2.5, 1.0, 0.1)
        gas = st.slider("Gas price level ×", 0.5, 3.0, 1.0, 0.1)
    return MarketSelection(cached.get_synthetic(days, seed, wind, solar, gas), "")


def _live_market() -> MarketSelection:
    yesterday = dt.date.today() - dt.timedelta(days=1)
    chosen = sidebar.date_input("Period to download", (yesterday - dt.timedelta(days=729), yesterday),
                                max_value=yesterday)
    with_weather = sidebar.checkbox("Include weather (Open-Meteo)", value=True)
    if sidebar.button("Load / refresh data", type="primary") and len(chosen) == 2:
        st.session_state["live"] = (str(chosen[0]), str(chosen[1]), with_weather)
        st.session_state.pop(WEATHER_FAILURES_KEY, None)         # a new click means: try the weather again
    if "live" not in st.session_state:
        raise MarketNotReadyError("info", "Choose a period (at least 12 months, ideally 2 years) and press **Load / refresh "
                                     "data** in the sidebar. Prices come from Energy-Charts (Fraunhofer ISE), weather "
                                     "from Open-Meteo. The price service allows only a few requests per minute, so the "
                                     "first load can take a few minutes.")
    start, end, weather_on = st.session_state["live"]
    failures = st.session_state.setdefault(WEATHER_FAILURES_KEY, {})
    return live_market(start, end, weather_on, failures, cached.get_live_prices, cached.get_weather)


def _uploaded_market() -> MarketSelection:
    uploaded = sidebar.file_uploader("CSV file", type="csv")
    with_weather = sidebar.checkbox("Add weather (Open-Meteo, needs internet)", value=False)
    if uploaded is None:
        raise MarketNotReadyError("info", "Upload a SMARD day-ahead price export, or a CSV with columns `timestamp, price` "
                                     "(optional: `load_fc, wind_fc, solar_fc`). Use at least 12 months of data, "
                                     "ideally 2 years.")
    failures = st.session_state.setdefault(WEATHER_FAILURES_KEY, {})
    return uploaded_market(uploaded.getvalue(), with_weather, failures, cached.parse_csv, cached.get_weather)


# ---------------- 2. forecast ----------------
def choose_forecast_settings() -> ForecastSettings:
    sidebar.header("2. Forecast")
    model_key = sidebar.selectbox("Model used for planning", MODEL_CHOICES, format_func=MODELS.get)
    min_train = sidebar.slider("Minimum training history (days)", 60, 365, 180, 30,
                               help="The ML model sees no data before this. Prices differ strongly between seasons, "
                                    "so more is better.")
    retrain = sidebar.select_slider("Retrain every (days)", [7, 14, 30, 60], 30)
    return ForecastSettings(model_key, min_train, retrain)


# ---------------- 3. storage ----------------
def choose_storage_settings() -> StorageSettings:
    sidebar.header("3. Storage")
    names = sidebar.multiselect("Technologies to compare", list(PRESETS), ["Lithium-ion battery", "Pumped hydro"])
    if not names:
        _stop_with("warning", "Select at least one storage technology in the sidebar.")
    primary_name = sidebar.selectbox("Technology to inspect in detail", names)
    base = PRESETS[primary_name]
    with sidebar.expander("Customise this technology", expanded=True):
        power = st.number_input("Power (MW)", 0.1, 1000.0, 1.0, 0.5)
        duration = st.slider("Duration at full power (h)", 0.5, 72.0, float(base.duration_h), 0.5)
        efficiency = st.slider("Round-trip efficiency (%)", 20, 100, int(base.round_trip_eff * 100)) / 100
        self_discharge = st.slider("Self-discharge (% per day)", 0.0, 10.0, base.self_discharge_per_day * 100, 0.05) / 100
        wear = st.slider("Wear cost (€/MWh moved)", 0.0, 20.0, base.degradation_eur_per_mwh, 0.5)
        cycles = st.slider("Max full cycles per day (0 = no limit)", 0.0, 4.0, 0.0, 0.5)
        start_charge = st.slider("Starting charge (%)", 10, 90, 50) / 100
    end_rule = END_RULES[sidebar.radio(
        "End-of-day rule", list(END_RULES),
        help="Strict: the store must end each day at least as full as the simulation started, which can force "
             "expensive evening purchases. Value: leftover energy counts as worth the day's average price.")]
    primary = dataclasses.replace(
        base, power_mw=power, duration_h=duration, round_trip_eff=efficiency, self_discharge_per_day=self_discharge,
        degradation_eur_per_mwh=wear, soc_start=min(max(start_charge, base.soc_min), base.soc_max),
        max_cycles_per_day=cycles or None)
    return StorageSettings(names, primary_name, primary, power, cycles or None, end_rule)


# ---------------- 4. period ----------------
def choose_period(first: dt.date, last: dt.date) -> Period:
    sidebar.header("4. Period")
    chosen = sidebar.date_input("Simulate from … to", (first, last), min_value=first, max_value=last)
    if len(chosen) != 2:
        st.stop()
    return Period(*chosen)


def _stop_with(kind: str, message: str):
    """Show a title and a message in the main area, then stop this run of the script."""
    st.title("GridStore")
    getattr(st, kind)(message)
    st.stop()
