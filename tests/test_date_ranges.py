import pandas as pd
import pytest

from gridstore.providers.date_ranges import split_into_chunks


def test_short_period_is_one_chunk():
    start, end = pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-10")
    assert split_into_chunks(start, end, 30) == [(start, end)]


def test_long_period_is_split_without_gaps_or_overlap():
    chunks = split_into_chunks(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-25"), 10)
    assert [(a.day, b.day) for a, b in chunks] == [(1, 10), (11, 20), (21, 25)]


def test_single_day_period():
    day = pd.Timestamp("2024-05-05")
    assert split_into_chunks(day, day, 7) == [(day, day)]


def test_chunk_length_below_one_is_rejected():
    with pytest.raises(ValueError):
        split_into_chunks(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02"), 0)
