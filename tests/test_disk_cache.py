import contextlib
import time

import pandas as pd

from gridstore.providers.disk_cache import DiskCache


def table() -> pd.DataFrame:
    return pd.DataFrame({"price": [1.0, 2.0]}, index=pd.date_range("2024-01-01", periods=2, freq="h"))


def test_second_call_uses_the_file_instead_of_downloading(tmp_path):
    cache, calls = DiskCache(tmp_path), []

    def build():
        calls.append(1)
        return table()

    first = cache.get_or_build("price", "key", build, max_age_s=3600)
    second = cache.get_or_build("price", "key", build, max_age_s=3600)
    assert len(calls) == 1 and list(second["price"]) == list(first["price"])
    assert isinstance(second.index, pd.DatetimeIndex)


def test_old_file_is_downloaded_again(tmp_path):
    now = [time.time()]
    cache, calls = DiskCache(tmp_path, clock=lambda: now[0]), []

    def build():
        calls.append(1)
        return table()

    cache.get_or_build("price", "key", build, max_age_s=3600)
    now[0] += 2 * 3600
    cache.get_or_build("price", "key", build, max_age_s=3600)
    assert len(calls) == 2


def test_different_keys_use_different_files(tmp_path):
    cache = DiskCache(tmp_path)
    assert cache._path("price", "a") != cache._path("price", "b")
    assert cache._path("price", "a") != cache._path("weather", "a")


def test_failed_download_leaves_no_file_behind(tmp_path):
    cache = DiskCache(tmp_path)

    def broken():
        raise RuntimeError("network down")

    with contextlib.suppress(RuntimeError):
        cache.get_or_build("price", "key", broken, max_age_s=3600)
    assert not cache._path("price", "key").exists()
