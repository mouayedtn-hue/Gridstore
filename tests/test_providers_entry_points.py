import pandas as pd
import pytest

import gridstore.providers as providers
from gridstore.providers import ProviderError
from gridstore.providers import __main__ as live_check


class FakePriceProvider:
    def __init__(self, client, cache):
        pass

    def fetch(self, start, end):
        return pd.Series([1.0, 2.0], name="price")


class FakeWeatherProvider(FakePriceProvider):
    def fetch(self, start, end):
        return pd.DataFrame({"wx_wind": [1.0, 2.0, 3.0]})


def test_fetch_prices_builds_the_default_provider(monkeypatch):
    monkeypatch.setattr(providers, "EnergyChartsPriceProvider", FakePriceProvider)
    assert providers.fetch_prices("2024-01-01", "2024-01-02").tolist() == [1.0, 2.0]


def test_fetch_weather_builds_the_default_provider(monkeypatch):
    monkeypatch.setattr(providers, "OpenMeteoWeatherProvider", FakeWeatherProvider)
    assert len(providers.fetch_weather("2024-01-01", "2024-01-02")) == 3


def test_check_service_reports_success(capsys):
    assert live_check.check_service("Prices", lambda: [1, 2, 3]) is True
    assert "Prices: OK, 3 hours" in capsys.readouterr().out


def test_check_service_reports_a_provider_error_instead_of_crashing(capsys):
    def failing():
        raise ProviderError("Giving up after 4 attempts")

    assert live_check.check_service("Weather", failing) is False
    assert "Weather: FAILED" in capsys.readouterr().out


@pytest.mark.parametrize("prices_work, weather_work, exit_code", [(True, True, 0), (True, False, 1), (False, True, 1)])
def test_main_returns_a_non_zero_exit_code_if_a_service_fails(monkeypatch, prices_work, weather_work, exit_code):
    def service(works):
        def call(start, end):
            if not works:
                raise ProviderError("down")
            return [1]
        return call

    monkeypatch.setattr(live_check, "fetch_prices", service(prices_work))
    monkeypatch.setattr(live_check, "fetch_weather", service(weather_work))
    assert live_check.main() == exit_code
