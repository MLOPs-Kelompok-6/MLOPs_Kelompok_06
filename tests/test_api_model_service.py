"""Uji layanan model nyata: daftarkan SimpleCNN kecil ke registry sementara lalu muat lewat alias."""
import pytest

torch = pytest.importorskip("torch")
mlflow = pytest.importorskip("mlflow")

from PIL import Image

from api.model_service import MLflowModelService
from src.models.architectures import build_model
from src.models.register import register_with_alias

CLASSES = ["paper", "rock", "scissors"]


def _register(name: str) -> str:
    with mlflow.start_run():
        mlflow.log_param("img_size", 64)
        mlflow.log_dict({"classes": CLASSES}, "classes.json")
        info = mlflow.pytorch.log_model(build_model("simple_cnn", 3), artifact_path="model")
    return register_with_alias(info.model_uri, name, "champion")


def test_load_and_predict_via_alias(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_experiment("uji-api")
    version = _register("rps-api-test")
    svc = MLflowModelService("rps-api-test", "champion")
    assert not svc.loaded
    svc.load()
    assert svc.loaded and svc.info()["model_version"] == version
    out = svc.predict(Image.new("RGB", (120, 90), (10, 200, 30)))
    assert out["label"] in CLASSES
    assert abs(sum(out["probabilities"].values()) - 1.0) < 1e-5


def test_reload_follows_alias_to_new_version(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_experiment("uji-api")
    v1 = _register("rps-api-test2")
    svc = MLflowModelService("rps-api-test2", "champion")
    svc.load()
    assert svc.info()["model_version"] == v1
    v2 = _register("rps-api-test2")  # alias champion pindah ke versi baru
    svc.load()
    assert svc.info()["model_version"] == v2 != v1
