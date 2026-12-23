"""Download JSON from a web service politely: retry on network problems, wait when rate limited."""
from __future__ import annotations

import time
from collections.abc import Callable
from urllib.parse import urlparse

import requests

from .constants import USER_AGENT

MAX_RETRY_AFTER_S = 90


class ProviderError(RuntimeError):
    """A data problem described in words the user can act on."""


class HttpClient:
    """Role: network access. Knows nothing about prices or weather.

    `session` and `sleep` can be replaced in tests, so tests need no internet and no waiting.
    """

    def __init__(self, max_attempts: int = 4, timeout_s: int = 90,
                 session: requests.Session | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.max_attempts = max_attempts
        self.timeout_s = timeout_s
        self._session = session or requests.Session()   # a session re-uses the connection between calls
        self._sleep = sleep

    def get_json(self, url: str, params: dict):
        """Return the decoded JSON answer, or raise ProviderError after all attempts failed."""
        host = urlparse(url).netloc
        problem = "unknown problem"
        for attempt in range(1, self.max_attempts + 1):
            wait_s = self._backoff_s(attempt)
            try:
                response = self._session.get(url, params=params, headers={"User-Agent": USER_AGENT},
                                             timeout=self.timeout_s)
            except (requests.ConnectionError, requests.Timeout) as error:
                problem = f"no connection to {host} ({error.__class__.__name__})"
            except requests.RequestException as error:      # e.g. invalid URL: retrying cannot help
                raise ProviderError(f"Request to {host} failed: {error}") from error
            else:
                if response.status_code == 429:
                    problem = f"{host} says: too many requests"
                    wait_s = self._retry_after_s(response, default=wait_s)
                elif response.status_code >= 500:
                    problem = f"{host} answered HTTP {response.status_code}"
                elif response.status_code != 200:
                    raise ProviderError(f"{host} answered HTTP {response.status_code}: {response.text[:200]}")
                else:
                    return self._decode(response)
            if attempt < self.max_attempts:
                self._sleep(wait_s)
        raise ProviderError(f"Giving up after {self.max_attempts} attempts: {problem}. "
                            "Wait a minute and try again, or check VPN, firewall and antivirus settings.")

    @staticmethod
    def _backoff_s(attempt: int) -> float:
        """Wait 2, 4, 8, ... seconds between attempts."""
        return 2.0 ** attempt

    @staticmethod
    def _retry_after_s(response, default: float) -> float:
        """Use the waiting time the server asks for (header 'Retry-After'), but never more than 90 s."""
        try:
            return min(float(response.headers.get("Retry-After", default)), MAX_RETRY_AFTER_S)
        except ValueError:
            return default

    @staticmethod
    def _decode(response):
        try:
            return response.json()
        except ValueError as error:
            raise ProviderError("The server answer was not valid JSON.") from error
