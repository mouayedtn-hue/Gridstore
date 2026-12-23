import pandas as pd
import pytest

from gridstore.providers import ProviderError
from gridstore.ui.market_loading import LIVE_ATTRIBUTION, MarketNotReadyError, add_weather, live_market, uploaded_market

INDEX = pd.date_range("2024-01-01", periods=48, freq="h")
PRICES = pd.DataFrame({"price": 50.0}, index=INDEX)


class WeatherSource:
    """Counts the calls and either returns weather or raises ProviderError."""

    def __init__(self, fail=False):
        self.fail, self.calls = fail, []

    def __call__(self, start, end):
        self.calls.append((start, end))
        if self.fail:
            raise ProviderError("no connection")
        return pd.DataFrame({"wx_wind": 7.0}, index=INDEX)


def test_add_weather_joins_the_weather_columns():
    data, warning = add_weather(PRICES, {}, WeatherSource())
    assert "wx_wind" in data.columns and warning == ""


def test_failed_weather_download_keeps_the_prices_and_explains_why():
    data, warning = add_weather(PRICES, {}, WeatherSource(fail=True))
    assert list(data.columns) == ["price"]
    assert "no connection" in warning and "uses prices only" in warning


def test_failed_weather_download_is_not_repeated_until_the_memory_is_cleared():
    source, failures = WeatherSource(fail=True), {}
    add_weather(PRICES, failures, source)
    add_weather(PRICES, failures, source)
    assert len(source.calls) == 1
    failures.clear()
    add_weather(PRICES, failures, source)
    assert len(source.calls) == 2


def test_live_market_returns_prices_weather_and_attribution():
    weather = WeatherSource()
    market = live_market("2024-01-01", "2024-01-02", True, {}, lambda start, end: PRICES, weather)
    assert "wx_wind" in market.data.columns and market.attribution == LIVE_ATTRIBUTION
    assert market.weather_warning == "" and weather.calls == [("2024-01-01", "2024-01-02")]


def test_live_market_without_weather_never_asks_for_weather():
    weather = WeatherSource()
    market = live_market("2024-01-01", "2024-01-02", False, {}, lambda start, end: PRICES, weather)
    assert list(market.data.columns) == ["price"] and weather.calls == []


def test_live_market_reports_a_weather_problem_as_a_warning_not_an_error():
    market = live_market("2024-01-01", "2024-01-02", True, {}, lambda start, end: PRICES, WeatherSource(fail=True))
    assert list(market.data.columns) == ["price"] and "no connection" in market.weather_warning


def test_live_market_stops_with_an_error_when_the_prices_fail():
    def broken(start, end):
        raise ProviderError("Giving up after 4 attempts")

    with pytest.raises(MarketNotReadyError) as problem:
        live_market("2024-01-01", "2024-01-02", True, {}, broken, WeatherSource())
    assert problem.value.level == "error" and "Giving up" in problem.value.message and "Upload CSV" in problem.value.message


def test_uploaded_market_parses_the_file_and_names_the_sources():
    market = uploaded_market(b"raw", False, {}, lambda raw: PRICES, WeatherSource())
    assert market.attribution.startswith("Prices: Bundesnetzagentur") and "Open-Meteo" not in market.attribution
    with_weather = uploaded_market(b"raw", True, {}, lambda raw: PRICES, WeatherSource())
    assert "Open-Meteo" in with_weather.attribution and "wx_wind" in with_weather.data.columns


@pytest.mark.parametrize("error", [ValueError("bad"), IndexError("empty"), KeyError("column")])
def test_uploaded_market_turns_unreadable_files_into_a_readable_error(error):
    def parser(raw):
        raise error

    with pytest.raises(MarketNotReadyError) as problem:
        uploaded_market(b"raw", False, {}, parser, WeatherSource())
    assert problem.value.level == "error" and problem.value.message.startswith("Could not read the file")


def test_market_not_ready_error_carries_level_and_message():
    problem = MarketNotReadyError("info", "Upload a file")
    assert (problem.level, problem.message, str(problem)) == ("info", "Upload a file", "Upload a file")
