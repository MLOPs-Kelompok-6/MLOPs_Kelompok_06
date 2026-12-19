"""Data referensi drift: fitur gambar dari data latih v1 (distribusi yang dilihat model)."""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from src.data.common import ROOT, load_params
from src.features.image_io import load_rgb
from src.monitoring.image_features import image_features


def build_reference(params: dict, root: Path = ROOT, manifest: str = "v1_train.csv") -> pd.DataFrame:
    split_dir = root / params["split"]["out_dir"]
    with open(split_dir / manifest, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    records = []
    for r in rows:
        feats = image_features(load_rgb(root / r["path"]))
        records.append({"path": r["path"], "label": r["label"], **feats})
    return pd.DataFrame(records)


def main() -> None:
    params = load_params()
    df = build_reference(params)
    out = ROOT / params["monitoring"]["reference_csv"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Referensi: {len(df)} gambar -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
