"""Runs the real Streamlit page without a browser."""
import pytest
from streamlit.testing.v1 import AppTest

from utils import store
from utils.config import ROOT


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("EMERGENCY_DB", str(tmp_path / "t.db"))
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()


def press(app, label):
    return next(b for b in app.button if b.label == label).click().run()


def test_request_and_close(app):
    assert not app.exception
    press(app, "🔴 Request help")
    assert not app.exception and not app.error
    assert any("Incident #1" in s.value for s in app.subheader)
    press(app, "Close incident and free the unit")
    assert not app.exception
    assert store.busy_units(app.session_state["db"]) == {}
    press(app, "New request")
    assert not app.exception


def test_fire_units_run_out_with_a_message(app):
    next(s for s in app.selectbox if s.label == "Emergency type").select("fire").run()
    for _ in range(4):
        press(app, "🔴 Request help")
    assert not app.exception
    assert "No free" in app.error[0].value


def test_map_mode_waits_for_a_click(app):
    app.radio[0].set_value("Click on map").run()
    assert not app.exception
    assert next(b for b in app.button if "Request help" in b.label).disabled


def test_public_visitors_do_not_share_a_log(monkeypatch):
    monkeypatch.delenv("EMERGENCY_DB", raising=False)
    first, second = (AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run() for _ in range(2))
    press(first, "🔴 Request help")
    assert len(store.all_incidents(first.session_state["db"])) == 1
    assert len(store.all_incidents(second.session_state["db"])) == 0
