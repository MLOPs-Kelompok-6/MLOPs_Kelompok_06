"""Baca log prediksi API dan gabungkan dengan label sebenarnya (lewat hash file)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from src.data.common import sha256_file


def load_prediction_log(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"log prediksi tidak ditemukan: {path}")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return pd.DataFrame(rows)


def label_map(manifests: list[Path], root: Path) -> dict[str, str]:
    """{sha256 isi file: label sebenarnya} dari manifest CSV."""
    mapping: dict[str, str] = {}
    for m in manifests:
        with open(m, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                mapping[sha256_file(root / r["path"])] = r["label"]
    return mapping


def attach_labels(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    out = df.copy()
    out["true_label"] = out["image_sha256"].map(mapping)
    return out


def select_model_version(df: pd.DataFrame, version: str | None = None) -> pd.DataFrame:
    """Kinerja dihitung per versi model. Default: versi terbaru yang muncul di log."""
    if version is None:
        version = str(max(df["model_version"].astype(int)))
    return df[df["model_version"].astype(str) == str(version)].copy()
