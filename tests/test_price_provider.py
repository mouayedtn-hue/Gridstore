import pandas as pd
import pytest

from gridstore.providers.disk_cache import DiskCache
from gridstore.providers.http_client import ProviderError
from gridstore.providers.prices import EnergyChartsPriceProvider, _price_of, parse_energy_charts_price

PAYLOAD = {"data": [{"timestamp": "2026-01-01T00:00:00+01:00", "values": {"price": 10.0}},
                    {"timestamp": "2026-01-01T00:15:00+01:00", "values": {"price": 20.0}},
                    {"timestamp": "2026-01-01T01:00:00+01:00", "values": {"price": None}},
                    {"timestamp": "2026-01-01T02:00:00+01:00", "values": {"price": 30.0}}]}


def test_quarter_hours_are_averaged_and_missing_values_dropped():
    prices = parse_energy_charts_price(PAYLOAD)
    assert prices.iloc[0] == pytest.approx(15.0) and len(prices) == 2
    assert prices.index[0] == pd.Timestamp("2026-01-01 00:00")          # local time, no time-zone marker


def test_empty_answer_is_an_error():
    with pytest.raises(ProviderError):
        parse_energy_charts_price({"data": []})


def test_price_is_found_even_if_the_key_has_another_name():
    assert _price_of({"values": {"price": 5.0}}) == 5.0
    assert _price_of({"values": {"day_ahead": 7.0}}) == 7.0
    assert pd.isna(_price_of({}))


class FakeClient:
    def __init__(self):
        self.requests = []

    def get_json(self, url, params):
        self.requests.append(params)
        return PAYLOAD


def test_provider_downloads_once_and_then_uses_the_cache(tmp_path):
    client = FakeClient()
    provider = EnergyChartsPriceProvider(client, DiskCache(tmp_path), pause=lambda s: None)
    first = provider.fetch("2026-01-01", "2026-01-01")
    second = provider.fetch("2026-01-01", "2026-01-01")
    assert len(client.requests) == 1 and first.name == "price" and list(first) == list(second)
    assert client.requests[0]["bzn"] == "DE-LU"


def test_long_period_is_downloaded_in_several_requests(tmp_path):
    client = FakeClient()
    EnergyChartsPriceProvider(client, DiskCache(tmp_path), pause=lambda s: None).fetch("2024-01-01", "2025-06-01")
    assert len(client.requests) == 2
