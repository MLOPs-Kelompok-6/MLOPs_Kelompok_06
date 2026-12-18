"""Dataset PyTorch dari manifest CSV (hasil `src.data.split`)."""
from __future__ import annotations

import csv
from pathlib import Path

from torch.utils.data import DataLoader, Dataset

from src.data.common import ROOT
from src.features.image_io import load_rgb
from src.features.preprocessing import build_transform


class ManifestDataset(Dataset):
    def __init__(self, csv_path: Path, root: Path, classes: list[str], transform,
                 max_per_class: int | None = None):
        self.root, self.transform = root, transform
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if max_per_class:  # untuk smoke test
            kept, seen = [], {}
            for r in rows:
                seen[r["label"]] = seen.get(r["label"], 0) + 1
                if seen[r["label"]] <= max_per_class:
                    kept.append(r)
            rows = kept
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows[i]
        img = load_rgb(self.root / r["path"])
        return self.transform(img), self.class_to_idx[r["label"]]


def make_loaders(params: dict, prefix: str = "v1", root: Path = ROOT,
                 max_per_class: int | None = None, img_size: int | None = None):
    """Mengembalikan (train, val, test) DataLoader untuk manifest `<prefix>_*.csv`."""
    t, classes = params["train"], params["data"]["classes"]
    size = img_size or t["img_size"]
    split_dir = root / params["split"]["out_dir"]
    loaders = []
    for part in ("train", "val", "test"):
        ds = ManifestDataset(
            split_dir / f"{prefix}_{part}.csv", root, classes,
            build_transform(size, augment=(t["augment"] and part == "train")),
            max_per_class=max_per_class,
        )
        loaders.append(DataLoader(
            ds, batch_size=t["batch_size"], shuffle=(part == "train"),
            num_workers=t["num_workers"],
        ))
    return tuple(loaders)
