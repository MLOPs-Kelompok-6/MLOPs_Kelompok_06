"""Memuat model dari MLflow Model Registry lewat alias (models:/<nama>@<alias>)."""
from __future__ import annotations

import mlflow
from mlflow import MlflowClient
from PIL import Image


class MLflowModelService:
    def __init__(self, name: str, alias: str):
        self.name, self.alias = name, alias
        self.loaded = False
        self._model = None
        self._transform = None
        self._classes: list[str] = []
        self._version: str | None = None
        self._run_id: str | None = None

    def load(self) -> None:
        """(Re)load model yang saat ini ditunjuk alias. Dipanggil saat start dan /reload."""
        from src.features.preprocessing import build_transform

        client = MlflowClient()
        mv = client.get_model_version_by_alias(self.name, self.alias)
        model = mlflow.pytorch.load_model(f"models:/{self.name}@{self.alias}", map_location="cpu")
        model.eval()
        run_id = mv.run_id
        classes = mlflow.artifacts.load_dict(f"runs:/{run_id}/classes.json")["classes"]
        img_size = int(client.get_run(run_id).data.params["img_size"])
        self._model, self._classes = model, classes
        self._transform = build_transform(img_size, augment=False)
        self._version, self._run_id = str(mv.version), run_id
        self.loaded = True

    def info(self) -> dict:
        return {
            "model_name": self.name, "model_alias": self.alias,
            "model_version": self._version, "run_id": self._run_id,
            "classes": self._classes,
        }

    def predict(self, img: Image.Image) -> dict:
        import torch

        x = self._transform(img).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(self._model(x), dim=1)[0].tolist()
        best = max(range(len(probs)), key=probs.__getitem__)
        return {
            "label": self._classes[best],
            "confidence": float(probs[best]),
            "probabilities": {c: float(p) for c, p in zip(self._classes, probs)},
        }
