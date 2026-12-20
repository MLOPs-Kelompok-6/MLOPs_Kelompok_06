import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

from src.data.common import ROOT


def test_app_shows_error_when_api_down(monkeypatch):
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")
    at = AppTest.from_file(str(ROOT / "ui/app.py"), default_timeout=30).run()
    assert not at.exception
    assert any("tidak dapat dihubungi" in e.value for e in at.sidebar.error)
    assert any("belum siap" in w.value for w in at.warning)
