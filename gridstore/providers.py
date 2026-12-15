"""Live data providers (need internet).

- Day-ahead prices: Energy-Charts API (Fraunhofer ISE). DE-LU prices are CC BY 4.0,
  source Bundesnetzagentur | SMARD.de. The price endpoint allows only ~2 requests/minute.
- Weather: Open-Meteo Historical Forecast API (DWD ICON model), CC BY 4.0, attribution required.

NOTE: written from the public documentation and tested with fake responses only.
The first real call must be tried on a machine with internet access.
"""
from __future__ import annotations
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

TZ = "Europe/Berlin"
CACHE_DIR = Path("data_cache")
HEADERS = {"User-Agent": "GridStore-student-project/0.2"}
PRICE_URL = "https://api.energy-charts.info/v2/price"
WEATHER_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

# (latitude, longitude, is_north_coast). Spread over Germany so wind and sun are not one-city guesses.
WEATHER_POINTS = {
    "Husum": (54.48, 9.05, True), "Hamburg": (53.55, 9.99, True), "Berlin": (52.52, 13.40, False),
    "Dortmund": (51.51, 7.47, False), "Frankfurt": (50.11, 8.68, False), "Munich": (48.14, 11.58, False),
}
WEATHER_VARS = ["temperature_2m", "wind_speed_100m", "shortwave_radiation"]


class ProviderError(RuntimeError):
    """Raised with a message a student can act on."""


def _get(url: str, params: dict, retries: int = 4, timeout: int = 90):
    for _ in range(retries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
        except requests.RequestException as e:
            raise ProviderError(f"No connection to {url.split('/')[2]}: {e}") from e
        if r.status_code == 429:                       # rate limit: wait as the server asks, then retry
            time.sleep(min(float(r.headers.get("Retry-After", 30)), 90))
            continue
        if r.status_code != 200:
            raise ProviderError(f"{url.split('/')[2]} answered HTTP {r.status_code}: {r.text[:200]}")
        try:
            return r.json()
        except ValueError as e:
            raise ProviderError("The server answer was not valid JSON.") from e
    raise ProviderError("Rate limit reached. Wait one or two minutes and try again.")


def _to_local_hourly(index_utc: pd.DatetimeIndex, values) -> pd.Series:
    s = pd.Series(pd.to_numeric(pd.Series(values), errors="coerce").values, index=index_utc)
    s.index = s.index.tz_convert(TZ).tz_localize(None)       # same convention as the SMARD loader
    return s.sort_index().resample("h").mean()


# ---------------- prices ----------------
def parse_energy_charts_price(payload: dict) -> pd.Series:
    rows = payload.get("data") or []
    if not rows:
        raise ProviderError("Energy-Charts returned no price data for this period.")
    ts = pd.to_datetime([r["timestamp"] for r in rows], utc=True)
    vals = []
    for r in rows:
        v = r.get("values") or {}
        key = "price" if "price" in v else next(iter(v), None)
        vals.append(v.get(key) if key else np.nan)
    return _to_local_hourly(ts, vals).dropna()


def _chunks(start: pd.Timestamp, end: pd.Timestamp, days: int):
    t = start
    while t <= end:
        yield t, min(t + pd.Timedelta(days=days - 1), end)
        t += pd.Timedelta(days=days)


def _cached(name: str, key: str, build):
    CACHE_DIR.mkdir(exist_ok=True)
    f = CACHE_DIR / f"{name}_{hashlib.md5(key.encode()).hexdigest()[:10]}.csv"
    if f.exists() and time.time() - f.stat().st_mtime < 6 * 3600:
        return pd.read_csv(f, index_col=0, parse_dates=True)
    df = build()
    df.to_csv(f)
    return df


def fetch_prices(start: str, end: str, bzn: str = "DE-LU") -> pd.Series:
    """Hourly day-ahead prices (EUR/MWh), local time without time-zone marker."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)

    def build():
        parts = []
        for a, b in _chunks(s, e, 365):
            payload = _get(PRICE_URL, {"bzn": bzn, "start": a.date().isoformat(), "end": b.date().isoformat()})
            parts.append(parse_energy_charts_price(payload))
            time.sleep(1)
        return pd.concat(parts).groupby(level=0).mean().to_frame("price")

    return _cached("price", f"{bzn}{start}{end}", build)["price"].rename("price")


# ---------------- weather ----------------
def parse_open_meteo(payload) -> pd.DataFrame:
    """Average the point forecasts into a few Germany-wide features (names start with 'wx_')."""
    locs = payload if isinstance(payload, list) else [payload]
    frames, north = [], []
    for i, loc in enumerate(locs):
        h = loc.get("hourly")
        if not h or "time" not in h:
            raise ProviderError("Open-Meteo answer has no hourly data.")
        idx = pd.to_datetime(h["time"], utc=True)
        frames.append(pd.DataFrame({v: pd.to_numeric(pd.Series(h.get(v, [np.nan] * len(idx))), errors="coerce").values
                                    for v in WEATHER_VARS}, index=idx))
        names = list(WEATHER_POINTS.values())
        north.append(bool(names[i][2]) if i < len(names) else False)
    mean = sum(frames) / len(frames)
    out = pd.DataFrame({"wx_radiation": mean["shortwave_radiation"], "wx_wind": mean["wind_speed_100m"],
                        "wx_temp": mean["temperature_2m"]})
    nf = [f for f, n in zip(frames, north) if n]
    out["wx_wind_north"] = (sum(f["wind_speed_100m"] for f in nf) / len(nf)) if nf else out["wx_wind"]
    out.index = out.index.tz_convert(TZ).tz_localize(None)
    return out.sort_index().groupby(level=0).mean().resample("h").mean()


def fetch_weather(start: str, end: str) -> pd.DataFrame:
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    pts = list(WEATHER_POINTS.values())

    def build():
        parts = []
        for a, b in _chunks(s, e, 120):
            payload = _get(WEATHER_URL, {
                "latitude": ",".join(str(p[0]) for p in pts), "longitude": ",".join(str(p[1]) for p in pts),
                "start_date": (a - pd.Timedelta(days=1)).date().isoformat(), "end_date": (b + pd.Timedelta(days=1)).date().isoformat(),
                "hourly": ",".join(WEATHER_VARS), "timezone": "UTC", "wind_speed_unit": "ms"})
            parts.append(parse_open_meteo(payload))
        return pd.concat(parts).groupby(level=0).mean()

    return _cached("weather", f"{start}{end}", build)


if __name__ == "__main__":        # quick live check:  python -m gridstore.providers
    import datetime as _dt
    end = _dt.date.today() - _dt.timedelta(days=2)
    start = end - _dt.timedelta(days=6)
    p = fetch_prices(str(start), str(end))
    print("prices:", len(p), "hours, mean", round(p.mean(), 1), "EUR/MWh\n", p.tail(3))
    w = fetch_weather(str(start), str(end))
    print("weather:", len(w), "hours\n", w.describe().round(1))
