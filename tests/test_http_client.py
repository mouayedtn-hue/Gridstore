import pytest
import requests

from gridstore.providers.http_client import HttpClient, ProviderError


class FakeResponse:
    def __init__(self, status_code=200, payload=None, headers=None, text=""):
        self.status_code, self._payload, self.headers, self.text = status_code, payload, headers or {}, text

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeSession:
    """Returns the prepared answers one after the other; an Exception in the list is raised."""
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), 0

    def get(self, url, params, headers, timeout):
        self.calls += 1
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def make_client(*answers, attempts=3):
    waits = []
    session = FakeSession(*answers)
    return HttpClient(max_attempts=attempts, session=session, sleep=waits.append), session, waits


URL = "https://example.org/data"


def test_returns_json_on_success():
    client, _, waits = make_client(FakeResponse(payload={"a": 1}))
    assert client.get_json(URL, {}) == {"a": 1} and waits == []


def test_connection_reset_is_retried_with_growing_pauses():
    reset = requests.ConnectionError("Connection aborted (10054)")
    client, session, waits = make_client(reset, reset, FakeResponse(payload={"ok": True}))
    assert client.get_json(URL, {}) == {"ok": True}
    assert session.calls == 3 and waits == [2.0, 4.0]


def test_gives_up_after_all_attempts_with_helpful_message():
    client, session, waits = make_client(*[requests.Timeout()] * 3)
    with pytest.raises(ProviderError, match="Giving up after 3 attempts.*example.org"):
        client.get_json(URL, {})
    assert session.calls == 3 and len(waits) == 2          # no pointless wait after the last attempt


def test_rate_limit_waits_as_the_server_asks_but_at_most_90_seconds():
    limited = FakeResponse(429, headers={"Retry-After": "500"})
    client, _, waits = make_client(limited, FakeResponse(payload={}))
    client.get_json(URL, {})
    assert waits == [90.0]


def test_rate_limit_with_unreadable_header_uses_default_pause():
    client, _, waits = make_client(FakeResponse(429, headers={"Retry-After": "soon"}), FakeResponse(payload={}))
    client.get_json(URL, {})
    assert waits == [2.0]


def test_server_error_is_retried():
    client, session, _ = make_client(FakeResponse(503), FakeResponse(payload={"x": 1}))
    assert client.get_json(URL, {}) == {"x": 1} and session.calls == 2


def test_client_error_is_not_retried():
    client, session, _ = make_client(FakeResponse(404, text="not found"))
    with pytest.raises(ProviderError, match="HTTP 404"):
        client.get_json(URL, {})
    assert session.calls == 1


def test_invalid_url_is_not_retried():
    client, session, _ = make_client(requests.exceptions.InvalidURL("bad"))
    with pytest.raises(ProviderError, match="failed"):
        client.get_json(URL, {})
    assert session.calls == 1


def test_invalid_json_is_reported():
    client, _, _ = make_client(FakeResponse(200, payload=None))
    with pytest.raises(ProviderError, match="not valid JSON"):
        client.get_json(URL, {})


def test_requests_identify_the_application_and_its_version():
    from gridstore import __version__
    from gridstore.providers.constants import USER_AGENT
    assert f"GridStore/{__version__}" == USER_AGENT
