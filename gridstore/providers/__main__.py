"""Quick live check of both web services:  python -m gridstore.providers"""
from __future__ import annotations

import datetime as dt
import sys
from collections.abc import Callable

from . import ProviderError, fetch_prices, fetch_weather

CHECK_DAYS = 7


def check_service(name: str, download: Callable[[], object]) -> bool:
    """Run one download and print a short result. Returns True if it worked."""
    try:
        result = download()
    except ProviderError as error:
        print(f"{name}: FAILED\n  {error}")
        return False
    print(f"{name}: OK, {len(result)} hours")
    return True


def main() -> int:
    """Check prices and weather for the last week. The exit code is 0 only if both services answered."""
    end = dt.date.today() - dt.timedelta(days=2)
    start = end - dt.timedelta(days=CHECK_DAYS - 1)
    prices_ok = check_service("Energy-Charts prices", lambda: fetch_prices(str(start), str(end)))
    weather_ok = check_service("Open-Meteo weather", lambda: fetch_weather(str(start), str(end)))
    return 0 if prices_ok and weather_ok else 1


if __name__ == "__main__":
    sys.exit(main())
