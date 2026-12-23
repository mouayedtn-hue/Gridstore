import pandas as pd
import pytest

from gridstore.providers.disk_cache import DiskCache
from gridstore.providers.http_client import ProviderError
from gridstore.providers.weather import (
    WEATHER_POINTS,
    OpenMeteoWeatherProvider,
    _location_frame,
    _north_coast_wind,
    parse_open_meteo,
)

TIMES = ["2026-01-01T00:00", "2026-01-01T01:00"]


def location(wind):
    return {"hourly": {"time": TIMES, "temperature_2m": [1, 1], "wind_speed_100m": [wind, wind],
                       "shortwave_radiation": [0, 100]}}


def six_locations():
    return [location(w) for w in (10, 6, 2, 2, 2, 2)]       # the first two are the north-coast points


def test_points_are_averaged_into_germany_wide_features():
    out = parse_open_meteo(six_locations())
    assert out["wx_wind"].iloc[0] == pytest.approx(4.0)
    assert out["wx_wind_north"].iloc[0] == pytest.approx(8.0)
    assert out["wx_radiation"].iloc[1] == 100
    assert out.index[0] == pd.Timestamp("2026-01-01 01:00")            # UTC -> local time (+1 h in winter)


def test_answer_without_hourly_data_is_an_error():
    with pytest.raises(ProviderError):
        parse_open_meteo({"no": "data"})


def test_location_frame_fills_missing_variable_with_nan():
    frame = _location_frame({"hourly": {"time": TIMES, "wind_speed_100m": [1, 2]}})
    assert frame["wind_speed_100m"].tolist() == [1, 2] and frame["temperature_2m"].isna().all()


def test_north_coast_wind_falls_back_to_overall_wind_without_north_points():
    frames = [_location_frame(location(5))]
    fallback = pd.Series([9.0, 9.0], index=frames[0].index)
    south_only = (WEATHER_POINTS[2],)                                   # Berlin: not on the north coast
    assert _north_coast_wind(frames, south_only, fallback).tolist() == [9.0, 9.0]


class FakeClient:
    def __init__(self):
        self.requests = []

    def get_json(self, url, params):
        self.requests.append(params)
        return six_locations()


def test_request_covers_all_points_and_one_extra_day_before_the_period(tmp_path):
    client = FakeClient()
    OpenMeteoWeatherProvider(client, DiskCache(tmp_path), pause=lambda s: None).fetch("2026-01-10", "2026-01-20")
    params = client.requests[0]
    assert len(params["latitude"].split(",")) == len(WEATHER_POINTS)
    assert params["start_date"] == "2026-01-09" and params["end_date"] == "2026-01-20"


def test_long_period_is_split_and_every_piece_is_cached(tmp_path):
    client = FakeClient()
    provider = OpenMeteoWeatherProvider(client, DiskCache(tmp_path), pause=lambda s: None)
    provider.fetch("2026-01-01", "2026-04-30")                           # 120 days -> two pieces of 60 days
    provider.fetch("2026-01-01", "2026-04-30")
    assert len(client.requests) == 2


def test_a_wrong_number_of_locations_is_reported_instead_of_silently_truncated():
    with pytest.raises(ProviderError, match="returned 2 locations, expected 6"):
        parse_open_meteo(six_locations()[:2])
