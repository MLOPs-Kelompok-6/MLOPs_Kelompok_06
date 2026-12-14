"""Registrasi model ke MLflow Model Registry dengan alias (bukan nomor versi)."""
from __future__ import annotations

import mlflow
from mlflow import MlflowClient


def register_with_alias(model_uri: str, name: str, alias: str, tags: dict | None = None) -> str:
    """Daftarkan model dan pasang alias. Mengembalikan nomor versi (string)."""
    version = mlflow.register_model(model_uri, name, tags=tags or {})
    MlflowClient().set_registered_model_alias(name, alias, version.version)
    return str(version.version)


def passes_threshold(f1_macro: float, threshold: float) -> bool:
    return f1_macro >= threshold
