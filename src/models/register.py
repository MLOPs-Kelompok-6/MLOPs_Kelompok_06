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


def get_alias_version(name: str, alias: str) -> str | None:
    try:
        return str(MlflowClient().get_model_version_by_alias(name, alias).version)
    except Exception:  # noqa: BLE001 - alias belum ada
        return None


def promote_challenger(name: str, champion_alias: str, challenger_alias: str, previous_alias: str,
                       expected_version: str | None = None) -> dict:
    """Pindahkan alias champion ke challenger. Champion lama disimpan di alias `previous` (rollback).
    `expected_version` mencegah mempromosikan challenger lain dari yang sudah dievaluasi."""
    client = MlflowClient()
    challenger = get_alias_version(name, challenger_alias)
    if challenger is None:
        raise ValueError(f"alias '{challenger_alias}' belum ada: jalankan retraining dulu")
    if expected_version is not None and challenger != str(expected_version):
        raise ValueError(
            f"challenger saat ini v{challenger}, tetapi laporan evaluasi untuk v{expected_version}"
        )
    old = get_alias_version(name, champion_alias)
    if old == challenger:
        raise ValueError(f"v{challenger} sudah menjadi {champion_alias}")
    if old is not None:
        client.set_registered_model_alias(name, previous_alias, old)
    client.set_registered_model_alias(name, champion_alias, challenger)
    client.delete_registered_model_alias(name, challenger_alias)
    return {"old_champion": old, "new_champion": challenger}
