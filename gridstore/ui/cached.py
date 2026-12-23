"""Streamlit caches around the slow calculations, so a click in the sidebar does not repeat them."""
from __future__ import annotations

import io

import streamlit as st

from ..data import load_prices_csv, synthetic_market
from ..forecast import walk_forward
from ..optimization import run_strategy
from ..providers import fetch_prices, fetch_weather

SIX_HOURS = 6 * 3600


@st.cache_data(show_spinner="Generating market data…")
def get_synthetic(days, seed, wind, solar, gas):
    return synthetic_market(days, seed, wind_scale=wind, solar_scale=solar, gas_level=gas)


@st.cache_data(show_spinner="Reading file…")
def parse_csv(raw: bytes):
    return load_prices_csv(io.BytesIO(raw))


@st.cache_data(ttl=SIX_HOURS, show_spinner="Downloading day-ahead prices from Energy-Charts "
                                           "(the first load can take a few minutes)…")
def get_live_prices(start: str, end: str):
    return fetch_prices(start, end).to_frame("price")


@st.cache_data(ttl=SIX_HOURS, show_spinner="Downloading weather from Open-Meteo…")
def get_weather(start: str, end: str):
    return fetch_weather(start, end)


@st.cache_data(show_spinner="Training the forecast model (walk-forward). The first run takes a while…")
def get_forecasts(df, min_train_days, retrain_days, models):
    return walk_forward(df, min_train_days=min_train_days, retrain_days=retrain_days, models=models)


@st.cache_data(show_spinner="Optimising storage schedule…")
def simulate(actual, forecast, tech, end_rule):
    return run_strategy(actual, forecast, tech, end_rule)
