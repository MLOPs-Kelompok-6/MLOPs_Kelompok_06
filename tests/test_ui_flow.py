import random

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from api.main import create_app
from tests.test_api import FakeService, png_b64
from ui.client import ApiClient, ApiError
from ui.flow import process_photo


class LowConfidence(FakeService):
    def predict(self, img):
        return {"label": "paper", "confidence": 0.35,
                "probabilities": {"paper": 0.35, "rock": 0.33, "scissors": 0.32}}


def png_bytes() -> bytes:
    import base64

    return base64.b64decode(png_b64())


def make_client(service, tmp_path):
    app = create_app(service, prediction_log=str(tmp_path / "p.jsonl"))
    tc = TestClient(app)
    tc.__enter__()  # jalankan lifespan (memuat model)
    return ApiClient("http://testserver", session=tc), tc


def test_health_and_predict(tmp_path):
    client, tc = make_client(FakeService(), tmp_path)
    try:
        assert client.health()["model_version"] == "1"
        pred = client.predict(png_bytes())
        assert pred["label"] == "rock" and pred["model_version"] == "1"
    finally:
        tc.__exit__(None, None, None)


def test_process_photo_played_outcome_is_consistent(tmp_path):
    client, tc = make_client(FakeService(), tmp_path)
    try:
        out = process_photo(client, png_bytes(), 0.6, rng=random.Random(1))
        assert out["status"] == "played" and out["player"] == "rock"
        assert out["computer"] in ("rock", "paper", "scissors")
        expected = {"rock": "draw", "paper": "lose", "scissors": "win"}[out["computer"]]
        assert out["result"] == expected
    finally:
        tc.__exit__(None, None, None)


def test_low_confidence_does_not_play(tmp_path):
    client, tc = make_client(LowConfidence(), tmp_path)
    try:
        out = process_photo(client, png_bytes(), 0.6)
        assert out["status"] == "low_confidence" and "result" not in out
    finally:
        tc.__exit__(None, None, None)


def test_invalid_image_raises_api_error(tmp_path):
    client, tc = make_client(FakeService(), tmp_path)
    try:
        with pytest.raises(ApiError) as exc:
            client.predict(b"bukan gambar")
        assert exc.value.status == 422
    finally:
        tc.__exit__(None, None, None)


def test_model_not_ready_raises_503(tmp_path):
    class Broken(FakeService):
        def load(self):
            raise RuntimeError("registry kosong")

    client, tc = make_client(Broken(loaded=False), tmp_path)
    try:
        with pytest.raises(ApiError) as exc:
            client.health()
        assert exc.value.status == 503
    finally:
        tc.__exit__(None, None, None)


def test_unreachable_api_raises_api_error():
    with pytest.raises(ApiError, match="tidak dapat dihubungi"):
        ApiClient("http://127.0.0.1:9", timeout=1).health()
