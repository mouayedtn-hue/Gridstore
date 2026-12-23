"""Read a CSV file into the project format: hourly index, column 'price' and optional forecast columns.

Accepts (a) a SMARD day-ahead export (';' separated, German decimals) or (b) a generic CSV with a
'timestamp' and 'price' column and optional load_fc / wind_fc / solar_fc. 15-minute data is averaged to hourly.
NOTE: tested on hand-made files only; check it against your real download.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

from .columns import EXOG

GERMAN_SEPARATOR = ";"
MAX_GAP_HOURS = 3                    # gaps up to this length are filled by interpolation
MISSING_MARKERS = {"-": np.nan, "": np.nan, "nan": np.nan}


def load_prices_csv(file) -> pd.DataFrame:
    """`file` is an open binary file (or upload) or a path."""
    text = _read_text(file)
    separator = _detect_separator(text)
    german = separator == GERMAN_SEPARATOR
    table = pd.read_csv(io.StringIO(text), sep=separator)
    columns = {name.lower().strip(): name for name in table.columns}

    times = pd.to_datetime(table[columns.get("timestamp") or table.columns[0]], dayfirst=german, errors="coerce")
    result = pd.DataFrame(index=times)
    result["price"] = _to_number(table[_find_price_column(table, columns)], german).values
    for name in EXOG:
        if name in columns:
            result[name] = _to_number(table[columns[name]], german).values
    return _to_hourly(result)


def _read_text(file) -> str:
    raw = file.read() if hasattr(file, "read") else Path(file).read_bytes()
    text = raw.decode("utf-8-sig", errors="replace")
    if not text.strip():
        raise ValueError("The file is empty.")
    return text


def _detect_separator(text: str) -> str:
    """';' if the header line has more semicolons than commas (German files), otherwise ','."""
    header = text.splitlines()[0]
    return GERMAN_SEPARATOR if header.count(";") > header.count(",") else ","


def _find_price_column(table: pd.DataFrame, columns: dict[str, str]) -> str:
    euro_columns = [name for name in table.columns if "€/mwh" in name.lower()]
    german_column = next((name for name in euro_columns if "deutschland" in name.lower()), None)
    chosen = columns.get("price") or german_column or (euro_columns[0] if euro_columns else None)
    if chosen is None:
        raise ValueError("No price column found. Use 'price' or a SMARD column containing '€/MWh'.")
    return chosen


def _to_number(column: pd.Series, german: bool) -> pd.Series:
    """Text like '1.234,5' becomes 1234.5 (German files); unreadable values become NaN."""
    if not pd.api.types.is_numeric_dtype(column):
        column = column.astype(str).str.strip()
        if german:
            column = column.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
        column = column.replace(MISSING_MARKERS)
    return pd.to_numeric(column, errors="coerce")


def _to_hourly(table: pd.DataFrame) -> pd.DataFrame:
    table = table[table.index.notna()].sort_index()
    hourly = table.resample("h").mean().interpolate(limit=MAX_GAP_HOURS).dropna(subset=["price"])
    hourly.index.name = "timestamp"
    return hourly
