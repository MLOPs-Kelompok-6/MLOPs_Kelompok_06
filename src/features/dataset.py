"""Dataset PyTorch dari manifest CSV (hasil `src.data.split`)."""
from __future__ import annotations

import csv
from pathlib import Path

from torch.utils.data import ConcatDataset, DataLoader, Dataset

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


def make_retrain_loaders(params: dict, root: Path = ROOT, img_size: int | None = None,
                         max_per_class: int | None = None):
    """Loader untuk v2. Mengembalikan (train, val, v1_test, new_test).

    train = v1_train + foto kelompok sesi 1-2 (diulang `new_repeat` kali per epoch).
    val   = v1_val + foto kelompok sesi 3, dengan foto kelompok diulang agar bobotnya setara
            (supaya pemilihan epoch terbaik tidak hanya ditentukan data v1 yang sudah sempurna).
    test  = v1_test dan foto kelompok sesi 4-5, tidak pernah dipakai melatih atau memilih epoch.
    """
    t, r, classes = params["train"], params["retrain"], params["data"]["classes"]
    size = img_size or t["img_size"]
    split_dir = root / params["split"]["out_dir"]

    def ds(name: str, augment: bool = False) -> ManifestDataset:
        return ManifestDataset(split_dir / f"{name}.csv", root, classes,
                               build_transform(size, augment=augment), max_per_class=max_per_class)

    aug = r["augment"]
    train = ConcatDataset([ds("v1_train", aug)] + [ds("new_train", aug)] * r["new_repeat"])
    v1_val, new_val = ds("v1_val"), ds("new_val")
    val_repeat = max(1, round(len(v1_val) / max(1, len(new_val))))
    val = ConcatDataset([v1_val] + [new_val] * val_repeat)

    def loader(d, shuffle=False):
        return DataLoader(d, batch_size=t["batch_size"], shuffle=shuffle, num_workers=t["num_workers"])

    return loader(train, True), loader(val), loader(ds("v1_test")), loader(ds("new_test"))
