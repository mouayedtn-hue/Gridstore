"""GridStore GUI.  Run with:  streamlit run app.py

This file only wires the layers together:
  sidebar (inputs) -> forecast -> simulation (services) -> headline + one output tab.
"""
import streamlit as st

from gridstore.data import data_report
from gridstore.services.analysis import compare_strategies
from gridstore.ui.cached import get_forecasts, simulate
from gridstore.ui.context import AnalysisContext
from gridstore.ui.headline import render_headline
from gridstore.ui.sidebar import choose_forecast_settings, choose_market_data, choose_period, choose_storage_settings
from gridstore.ui.tabs import TABS
from gridstore.ui.theme import configure_page

MIN_HISTORY_DAYS = 300


def main() -> None:
    configure_page()
    market = choose_market_data()
    report = data_report(market.data)
    if report.days < MIN_HISTORY_DAYS:
        st.title("GridStore")
        st.error(f"Only {report.days:.0f} days of data. Use at least about {MIN_HISTORY_DAYS} days "
                 "(the model needs training history plus a test period).")
        st.stop()

    forecast_settings = choose_forecast_settings()
    storage = choose_storage_settings()
    forecasts = get_forecasts(market.data, forecast_settings.min_train_days, forecast_settings.retrain_days,
                              forecast_settings.models_to_train)
    period = choose_period(forecasts.index[0].date(), forecasts.index[-1].date())

    in_period = (forecasts.index.date >= period.first) & (forecasts.index.date <= period.last)
    forecasts = forecasts[in_period]
    actual = market.data["price"].asfreq("h").loc[forecasts.index]
    if forecasts[forecast_settings.model_key].isna().all():
        st.error("Not enough training data for this model in the chosen period. Lower the minimum training history.")
        st.stop()

    comparison = compare_strategies(actual, forecasts[forecast_settings.model_key], forecasts["naive_weekday"],
                                    storage.primary, storage.end_rule, simulate)
    context = AnalysisContext(market, report, forecast_settings, storage, period, actual, forecasts, comparison)

    render_headline(context)
    # A radio button instead of st.tabs: Streamlit then runs only the tab that is shown, which saves a lot of time.
    chosen = st.radio("View", list(TABS), horizontal=True, label_visibility="collapsed")
    TABS[chosen](context)


main()
