import io

import pandas as pd
import pytest

from gridstore.data import load_prices_csv
from gridstore.data.csv_loader import _detect_separator, _find_price_column, _read_text, _to_hourly, _to_number


def csv_file(text: str) -> io.BytesIO:
    return io.BytesIO(text.encode("utf-8"))


def test_smard_style_file_is_loaded_with_german_numbers():
    index = pd.date_range("2024-01-01", periods=48, freq="h")
    lines = ["Datum von;Datum bis;Deutschland/Luxemburg [€/MWh] Originalauflösungen;DE/LU Nachbarn [€/MWh]"]
    for i, t in enumerate(index):
        lines.append(f"{t:%d.%m.%Y %H:%M};{t + pd.Timedelta(hours=1):%d.%m.%Y %H:%M};{50 + i},5;{10 + i},0")
    table = load_prices_csv(csv_file("\n".join(lines)))
    assert len(table) == 48 and table["price"].iloc[0] == pytest.approx(50.5) and table.index[0] == index[0]


def test_generic_file_keeps_optional_forecast_columns():
    table = load_prices_csv(csv_file("timestamp,price,wind_fc\n2024-01-01 00:00,10,5\n2024-01-01 01:00,20,6\n"))
    assert list(table.columns) == ["price", "wind_fc"] and table["price"].tolist() == [10, 20]


def test_quarter_hours_are_averaged_to_hours():
    rows = "\n".join(f"2024-01-01 00:{m:02d},{v}" for m, v in [(0, 10), (15, 20), (30, 30), (45, 40)])
    assert load_prices_csv(csv_file("timestamp,price\n" + rows))["price"].tolist() == [25.0]


def test_file_without_price_column_is_rejected():
    with pytest.raises(ValueError, match="No price column"):
        load_prices_csv(csv_file("timestamp,value\n2024-01-01 00:00,10\n"))


def test_a_path_can_be_given_instead_of_a_file(tmp_path):
    path = tmp_path / "prices.csv"
    path.write_text("timestamp,price\n2024-01-01 00:00,10\n")
    assert load_prices_csv(path)["price"].tolist() == [10]


def test_read_text_removes_the_byte_order_mark():
    assert _read_text(io.BytesIO("\ufefftimestamp,price".encode("utf-8"))) == "timestamp,price"


def test_read_text_rejects_empty_files():
    with pytest.raises(ValueError, match="empty"):
        _read_text(io.BytesIO(b"  \n"))


def test_separator_is_semicolon_for_german_files_and_comma_otherwise():
    assert _detect_separator("a;b;c\n1,5;2,5;3") == ";"
    assert _detect_separator("a,b,c\n1;2;3") == ","


def test_price_column_prefers_price_then_german_euro_column_then_any_euro_column():
    def find(*names):
        table = pd.DataFrame(columns=names)
        return _find_price_column(table, {name.lower().strip(): name for name in names})

    assert find("x [€/MWh]", "price") == "price"
    assert find("DE/LU Nachbarn [€/MWh]", "Deutschland/Luxemburg [€/MWh]") == "Deutschland/Luxemburg [€/MWh]"
    assert find("a", "Frankreich [€/MWh]") == "Frankreich [€/MWh]"
    with pytest.raises(ValueError):
        find("a", "b")


def test_german_numbers_markers_and_garbage_are_converted():
    column = pd.Series(["1.234,5", " 7,25 ", "-", "", "abc"])
    result = _to_number(column, german=True)
    assert result.iloc[:2].tolist() == [1234.5, 7.25] and result.iloc[2:].isna().all()


def test_numbers_that_are_already_numeric_are_left_alone():
    assert _to_number(pd.Series([1.5, 2.5]), german=True).tolist() == [1.5, 2.5]


def test_english_numbers_keep_their_decimal_point():
    assert _to_number(pd.Series(["1234.5"]), german=False).tolist() == [1234.5]


def test_to_hourly_sorts_drops_bad_times_and_fills_short_gaps_only():
    times = pd.to_datetime(["2024-01-01 03:00", "2024-01-01 00:00", None, "2024-01-01 06:00", "2024-01-01 12:00"])
    table = pd.DataFrame({"price": [3.0, 0.0, 99.0, 6.0, 12.0]}, index=times)
    hourly = _to_hourly(table)
    assert hourly.index.is_monotonic_increasing and 99.0 not in hourly["price"].values
    assert hourly["price"].loc["2024-01-01 01:00"] == pytest.approx(1.0)     # 2-hour gap: interpolated
    assert pd.Timestamp("2024-01-01 11:00") not in hourly.index              # 5-hour gap: left empty
    assert hourly.index.name == "timestamp"
