"""Smoke test: the whole app starts with the synthetic market and every tab can be opened without an error."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(scope="module")
def app():
    return AppTest.from_file(APP, default_timeout=180).run()


def test_app_starts_without_exception(app):
    assert not app.exception
    assert len(app.metric) >= 4                                         # the four key figures


def test_every_tab_opens_without_exception(app):
    view = next(radio for radio in app.radio if radio.label == "View")
    for name in view.options:
        view.set_value(name)
        app.run()
        assert not app.exception, name
        view = next(radio for radio in app.radio if radio.label == "View")
