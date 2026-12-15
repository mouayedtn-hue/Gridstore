"""Data sources: a synthetic market for offline use and a CSV loader for real data."""
from __future__ import annotations
import io
import numpy as np
import pandas as pd

EXOG = ["load_fc", "wind_fc", "solar_fc"]
# Calibration of the toy price formula (tuned so the demo resembles German day-ahead prices)
GAS_MULT, SLOPE, CENTER = 1.2, 2.2, 35.0


def synthetic_market(days: int = 540, seed: int = 0, start: str = "2023-01-01",
                     wind_scale: float = 1.0, solar_scale: float = 1.0,
                     gas_level: float = 1.0) -> pd.DataFrame:
    """Hourly toy market with German-like patterns. NOT real data.

    price = f(residual load) + gas cost + noise, so renewables push prices down
    and low-wind evenings push them up. Day-ahead forecasts = actual + noise.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days * 24, freq="h")
    n = len(idx)
    hour, doy = idx.hour.values, idx.dayofyear.values
    weekday = idx.dayofweek.values < 5

    season = np.cos(2 * np.pi * (doy - 15) / 365)             # +1 winter, -1 summer
    daily = 0.12 * np.sin(2 * np.pi * (hour - 9) / 24) + 0.08 * np.sin(4 * np.pi * (hour - 6) / 24)
    load = 55 * (1 + 0.10 * season + daily) * np.where(weekday, 1.0, 0.9)
    load += rng.normal(0, 1.2, n)

    ar = np.zeros(n)                                           # wind: slow AR(1) process
    for t in range(1, n):
        ar[t] = 0.97 * ar[t - 1] + rng.normal(0, 0.25)
    wind = np.clip(14 * wind_scale * (1 + 0.35 * season) * (1 + ar), 0, 60 * wind_scale)

    sun = np.clip(np.sin(np.pi * (hour - 5.5) / 15), 0, None)  # daylight bell
    cloud = np.repeat(np.clip(rng.beta(4, 2, days), 0.15, 1), 24)
    solar = 50 * solar_scale * sun * (0.55 - 0.45 * season) * cloud

    gas = np.repeat(40 * gas_level * np.exp(np.cumsum(rng.normal(0, 0.02, days))), 24)
    residual = load - wind - solar
    price = GAS_MULT * gas + SLOPE * (residual - CENTER)
    price = np.where(price < 0, price * 0.35, price)           # negative prices are shallow
    price += rng.normal(0, 4, n) + (rng.random(n) < 0.004) * rng.uniform(80, 250, n)

    df = pd.DataFrame({"price": price}, index=idx)
    df["load_fc"] = load + rng.normal(0, 1.5, n)
    df["wind_fc"] = np.clip(wind * (1 + rng.normal(0, 0.12, n)), 0, None)
    df["solar_fc"] = np.clip(solar * (1 + rng.normal(0, 0.10, n)), 0, None)
    df.index.name = "timestamp"
    return df


def load_prices_csv(file) -> pd.DataFrame:
    """Load a CSV into the project format (hourly index, 'price' + optional exog).

    Accepts (a) a SMARD day-ahead export (';' separated, German decimals) or
    (b) a generic CSV with a 'timestamp' and 'price' column and optional
    load_fc / wind_fc / solar_fc. 15-minute data is averaged to hourly.
    NOTE: tested on hand-made files only; check it against your real download.
    """
    raw = file.read() if hasattr(file, "read") else open(file, "rb").read()
    text = raw.decode("utf-8-sig", errors="replace")
    sep = ";" if text.splitlines()[0].count(";") > text.splitlines()[0].count(",") else ","
    df = pd.read_csv(io.StringIO(text), sep=sep)
    cols = {c.lower().strip(): c for c in df.columns}

    ts_col = cols.get("timestamp") or df.columns[0]
    eur = [c for c in df.columns if "€/mwh" in c.lower()]
    price_col = cols.get("price") or next((c for c in eur if "deutschland" in c.lower()), None) or (eur[0] if eur else None)
    if price_col is None:
        raise ValueError("No price column found. Use 'price' or a SMARD column containing '€/MWh'.")

    out = pd.DataFrame(index=pd.to_datetime(df[ts_col], dayfirst=(sep == ";"), errors="coerce"))
    def num(s):
        if not pd.api.types.is_numeric_dtype(s):          # text column: German "1.234,5" -> 1234.5
            s = s.astype(str).str.strip()
            if sep == ";":
                s = s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
            s = s.replace({"-": np.nan, "": np.nan, "nan": np.nan})
        return pd.to_numeric(s, errors="coerce")
    out["price"] = num(df[price_col]).values
    for c in EXOG:
        if c in cols:
            out[c] = num(df[cols[c]]).values
    out = out[out.index.notna()].sort_index()
    out = out.resample("h").mean().interpolate(limit=3).dropna(subset=["price"])
    out.index.name = "timestamp"
    return out


def data_report(df: pd.DataFrame) -> dict:
    """Quick quality summary shown in the GUI's Data tab."""
    idx, p = df.index, df["price"]
    expected = int((idx[-1] - idx[0]).total_seconds() // 3600) + 1
    return {"start": idx[0], "end": idx[-1], "days": expected / 24, "hours": len(df),
            "expected_hours": expected, "missing_hours": expected - len(df),
            "mean": float(p.mean()), "std": float(p.std()), "min": float(p.min()), "max": float(p.max()),
            "negative_share": float((p < 0).mean()),
            "features": [c for c in df.columns if c != "price"]}
