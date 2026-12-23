"""User flows through the real app (Streamlit's headless test runner). The web services are replaced by fakes."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from gridstore.data import synthetic_market
from gridstore.providers import ProviderError
from gridstore.ui import cached
from gridstore.ui.sidebar import SOURCE_LIVE

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PRICES = synthetic_market(days=400, seed=2)[["price"]]


def open_app():
    return AppTest.from_file(APP, default_timeout=240).run()


def select_view(app, name):
    next(radio for radio in app.radio if radio.label == "View").set_value(name)
    return app.run()


@pytest.fixture
def live_services(monkeypatch):
    """Prices work, weather always fails; the fake counts how often the weather is requested."""
    calls = {"weather": 0}

    def failing_weather(start, end):
        calls["weather"] += 1
        raise ProviderError("Giving up after 4 attempts: no connection to api.example.org")

    monkeypatch.setattr(cached, "get_live_prices", lambda start, end: PRICES)
    monkeypatch.setattr(cached, "get_weather", failing_weather)
    return calls


def test_live_source_waits_for_the_load_button():
    app = open_app()
    next(radio for radio in app.sidebar.radio if radio.label == "Source").set_value(SOURCE_LIVE)
    app.run()
    assert not app.exception and any("press **Load / refresh data**" in info.value for info in app.info)


@pytest.mark.slow
def test_failed_weather_download_is_reported_once_and_not_repeated_on_every_click(live_services):
    app = open_app()
    next(radio for radio in app.sidebar.radio if radio.label == "Source").set_value(SOURCE_LIVE)
    app.run()
    next(button for button in app.sidebar.button if button.label == "Load / refresh data").click()
    app.run()
    assert not app.exception
    assert any("Weather could not be loaded" in warning.value for warning in app.sidebar.warning)
    assert live_services["weather"] == 1
    select_view(app, "Data")                                       # another click: must not ask for weather again
    assert not app.exception and live_services["weather"] == 1


@pytest.mark.slow
def test_live_prices_without_weather_run_through_the_whole_app(live_services):
    app = open_app()
    next(radio for radio in app.sidebar.radio if radio.label == "Source").set_value(SOURCE_LIVE)
    app.run()
    next(box for box in app.sidebar.checkbox if box.label.startswith("Include weather")).uncheck()
    next(button for button in app.sidebar.button if button.label == "Load / refresh data").click()
    app.run()
    assert not app.exception and len(app.metric) >= 4 and live_services["weather"] == 0
    assert any("prices only" in info.value for info in app.info)            # price-only data gets the weather hint


@pytest.mark.slow
def test_sizing_tab_runs_the_analysis_when_the_button_is_pressed():
    app = open_app()
    select_view(app, "Sizing")
    next(button for button in app.button if button.label.startswith("Run sizing analysis")).click()
    app.run()
    assert not app.exception and len(app.dataframe) >= 1
