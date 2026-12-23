
import pandas as pd

from gridstore.ui import cached


def test_parse_csv_reads_uploaded_bytes():
    raw = b"timestamp,price\n2024-01-01 00:00,10\n2024-01-01 01:00,12\n"
    assert cached.parse_csv(raw)["price"].tolist() == [10.0, 12.0]


def test_get_synthetic_builds_the_scenario_with_the_given_scales():
    frame = cached.get_synthetic(30, 1, 2.0, 1.0, 1.0)
    assert len(frame) == 30 * 24 and {"price", "wind_fc"} <= set(frame.columns)


def test_get_live_prices_returns_a_one_column_table(monkeypatch):
    monkeypatch.setattr(cached, "fetch_prices", lambda start, end: pd.Series([5.0], name="price"))
    cached.get_live_prices.clear()
    assert list(cached.get_live_prices("2024-01-01", "2024-01-02").columns) == ["price"]


def test_get_weather_passes_the_period_to_the_provider(monkeypatch):
    seen = []

    def fake_weather(start, end):
        seen.append((start, end))
        return pd.DataFrame({"wx_wind": [1.0]})

    monkeypatch.setattr(cached, "fetch_weather", fake_weather)
    cached.get_weather.clear()
    cached.get_weather("2024-02-01", "2024-02-03")
    assert seen == [("2024-02-01", "2024-02-03")]


def test_get_forecasts_returns_the_naive_columns_even_without_training():
    frame = cached.get_synthetic(60, 1, 1.0, 1.0, 1.0)
    forecasts = cached.get_forecasts(frame, 30, 30, ())
    assert "naive_weekday" in forecasts.columns and len(forecasts) > 0


def test_simulate_runs_one_strategy():
    from gridstore.storage import PRESETS
    prices = cached.get_synthetic(30, 1, 1.0, 1.0, 1.0)["price"]
    result = cached.simulate(prices, prices, PRESETS["Pumped hydro"], "value")
    assert len(result) > 0 and "revenue" in result.columns
