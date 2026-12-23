"""The sidebar functions are called from a tiny script; their return value is read from the session state."""
import datetime as dt

from streamlit.testing.v1 import AppTest

from gridstore.ui import cached
from gridstore.ui.settings import ForecastSettings, MarketSelection, Period
from gridstore.ui.sidebar import SOURCE_LIVE

PRELUDE = "import datetime as dt\nimport streamlit as st\nfrom gridstore.ui import sidebar\n"


def call(expression: str, before: str = "") -> AppTest:
    script = f"{PRELUDE}{before}\nst.session_state['result'] = {expression}\n"
    return AppTest.from_string(script, default_timeout=180).run()


def test_choose_market_data_offers_the_synthetic_market_first():
    app = call("sidebar.choose_market_data()")
    selection = app.session_state["result"]
    assert not app.exception and isinstance(selection, MarketSelection)
    assert len(selection.data) == 540 * 24 and selection.attribution == ""


def test_choose_market_data_for_live_data_asks_for_the_load_button_and_stops():
    app = call("sidebar.choose_market_data()")
    app.sidebar.radio[0].set_value(SOURCE_LIVE).run()
    assert not app.exception
    assert any("press **Load / refresh data**" in info.value for info in app.info)
    assert app.title[0].value == "GridStore"


def test_synthetic_market_builds_the_demo_prices_from_the_sliders():
    app = call("sidebar._synthetic_market()")
    assert not app.exception and {"price", "wind_fc"} <= set(app.session_state["result"].data.columns)
    app.sidebar.slider[0].set_value(300).run()
    assert len(app.session_state["result"].data) == 300 * 24


def test_live_market_asks_for_the_load_button_before_anything_is_downloaded():
    app = call("sidebar._live_market()")
    assert "press **Load / refresh data**" in app.exception[0].value


def test_live_market_returns_the_downloaded_prices(monkeypatch):
    prices = cached.get_synthetic(30, 1, 1.0, 1.0, 1.0)[["price"]]
    monkeypatch.setattr(cached, "get_live_prices", lambda start, end: prices)
    app = call("sidebar._live_market()", "st.session_state['live'] = ('2024-01-01', '2024-01-30', False)")
    selection = app.session_state["result"]
    assert not app.exception and selection.data.equals(prices) and "Energy-Charts" in selection.attribution


def test_uploaded_market_asks_for_a_file_first():
    app = call("sidebar._uploaded_market()")
    assert "Upload a SMARD day-ahead price export" in app.exception[0].value


def test_stop_with_shows_the_message_and_ends_the_run():
    script = f"{PRELUDE}sidebar._stop_with('warning', 'Pick something')\nst.session_state['after'] = 1"
    app = AppTest.from_string(script).run()
    assert app.title[0].value == "GridStore" and app.warning[0].value == "Pick something"
    assert "after" not in app.session_state


def test_choose_forecast_settings_defaults_to_the_ml_correction_with_six_months_of_training():
    app = call("sidebar.choose_forecast_settings()")
    assert app.session_state["result"] == ForecastSettings("hgb_resid", 180, 30)


def test_choose_storage_settings_defaults_to_a_one_megawatt_lithium_battery():
    app = call("sidebar.choose_storage_settings()")
    settings = app.session_state["result"]
    assert settings.primary_name == "Lithium-ion battery" and settings.power_mw == 1.0
    assert settings.technologies == ["Lithium-ion battery", "Pumped hydro"]
    assert settings.end_rule == "value" and settings.max_cycles_per_day is None


def test_choose_storage_settings_passes_the_customised_values_on():
    app = call("sidebar.choose_storage_settings()")
    next(radio for radio in app.sidebar.radio if radio.label == "End-of-day rule").set_value("Return to starting charge")
    next(slider for slider in app.sidebar.slider if slider.label.startswith("Max full cycles")).set_value(2.0)
    app.run()
    settings = app.session_state["result"]
    assert settings.end_rule == "strict" and settings.max_cycles_per_day == 2.0
    assert settings.primary.max_cycles_per_day == 2.0


def test_choose_storage_settings_stops_when_no_technology_is_selected():
    app = call("sidebar.choose_storage_settings()")
    app.sidebar.multiselect[0].set_value([]).run()
    assert any("Select at least one storage technology" in warning.value for warning in app.warning)


def test_choose_period_returns_the_whole_range_by_default():
    app = call("sidebar.choose_period(dt.date(2024, 1, 1), dt.date(2024, 3, 1))")
    assert app.session_state["result"] == Period(dt.date(2024, 1, 1), dt.date(2024, 3, 1))
