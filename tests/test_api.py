import base64
import io
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient
from PIL import Image

from api.main import create_app


class FakeService:
    """Pengganti model nyata agar API bisa diuji tanpa torch/MLflow."""

    def __init__(self, loaded=True):
        self.loaded = loaded
        self.reload_calls = 0
        self.version = "1"

    def load(self):
        self.reload_calls += 1
        self.loaded = True

    def info(self):
        return {"model_name": "rps-classifier", "model_alias": "champion",
                "model_version": self.version, "run_id": "abc123",
                "classes": ["paper", "rock", "scissors"]}

    def predict(self, img):
        return {"label": "rock", "confidence": 0.9,
                "probabilities": {"paper": 0.05, "rock": 0.9, "scissors": 0.05}}


def png_b64(size=(40, 30), color=(200, 100, 50)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def client(tmp_path):
    log = tmp_path / "pred.jsonl"
    svc = FakeService()
    with TestClient(create_app(svc, prediction_log=str(log))) as c:
        c.log_path, c.svc = log, svc
        yield c


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_version"] == "1"
    assert body["model_alias"] == "champion"


def test_health_503_when_model_not_loaded(tmp_path):
    class Broken(FakeService):
        def load(self):
            raise RuntimeError("registry kosong")

    with TestClient(create_app(Broken(loaded=False), prediction_log=str(tmp_path / "p.jsonl"))) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json={"image_base64": png_b64()}).status_code == 503
        assert c.post("/reload").status_code == 503


def test_predict_valid_image(client):
    r = client.post("/predict", json={"image_base64": png_b64()})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "rock"
    assert 0.0 <= body["confidence"] <= 1.0
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-6
    assert body["model_version"] == "1"


def test_predict_accepts_data_url(client):
    r = client.post("/predict", json={"image_base64": "data:image/png;base64," + png_b64()})
    assert r.status_code == 200


@pytest.mark.parametrize("payload", [
    {},                                                   # field hilang
    {"image_base64": ""},                                 # kosong
    {"image_base64": "!!!bukan-base64!!!"},               # bukan base64
    {"image_base64": base64.b64encode(b"bukan gambar sama sekali").decode()},
    {"image_base64": 12345},                              # tipe salah
])
def test_predict_rejects_invalid_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_writes_log_with_features(client):
    client.post("/predict", json={"image_base64": png_b64(color=(255, 255, 255))})
    lines = client.log_path.read_text().strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["model_version"] == "1" and rec["label"] == "rock"
    assert rec["brightness"] > 250 and rec["width"] == 40 and len(rec["image_sha256"]) == 64
    assert {"timestamp", "latency_ms", "probabilities", "request_id"} <= set(rec)


def test_invalid_input_not_logged(client):
    client.post("/predict", json={"image_base64": "!!!"})
    assert not client.log_path.exists()


def test_reload_picks_up_new_model(client):
    assert client.get("/health").json()["model_version"] == "1"
    client.svc.version = "2"  # alias champion dipindah ke versi baru di registry
    r = client.post("/reload")
    assert r.status_code == 200 and r.json()["model_version"] == "2"
    assert client.get("/health").json()["model_version"] == "2"
    assert client.svc.reload_calls == 2  # sekali saat start, sekali saat /reload
