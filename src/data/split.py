"""Split data tetap (K1): v1 per grup tangan, foto kelompok per sesi. Hasil: CSV manifest."""
from __future__ import annotations

import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from src.data.common import ROOT, list_images, load_params

FIELDS = ["path", "label", "group"]


def group_of(filename: str, regex: str) -> str:
    """Id grup (tangan) dari nama file. Jika pola tidak cocok, tiap gambar jadi grupnya sendiri."""
    m = re.match(regex, filename)
    return m.group(1) if m else Path(filename).stem


def collect(directory: Path, root: Path, classes: list[str], extensions: list[str],
            group_regex: str) -> list[dict]:
    rows = []
    for cls in classes:
        for p in list_images(directory / cls, extensions):
            rows.append({
                "path": p.relative_to(root).as_posix(),
                "label": cls,
                "group": f"{cls}:{group_of(p.name, group_regex)}",
            })
    return rows


def split_by_group(rows: list[dict], val_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Pisahkan train/val per kelas dengan menjaga satu grup tidak terbelah."""
    train, val = [], []
    for label in sorted({r["label"] for r in rows}):
        label_rows = [r for r in rows if r["label"] == label]
        groups = sorted({r["group"] for r in label_rows})
        if len(groups) < 2:
            raise ValueError(f"kelas '{label}' hanya punya {len(groups)} grup, tidak bisa di-split")
        rng = random.Random(f"{seed}-{label}")
        rng.shuffle(groups)
        n_val = max(1, round(len(groups) * val_fraction))
        val_groups = set(groups[:n_val])
        for r in label_rows:
            (val if r["group"] in val_groups else train).append(r)
    return train, val


def split_new(directory: Path, root: Path, params: dict) -> dict[str, list[dict]]:
    """Foto kelompok dibagi per sesi supaya foto serupa tidak tersebar ke train dan uji."""
    d, v, s = params["data"], params["validate"], params["split"]
    pattern = re.compile(v["new_filename_pattern"])
    session_to_split = {}
    for name, key in (("train", "new_train_sessions"), ("val", "new_val_sessions"),
                      ("test", "new_test_sessions")):
        for sess in s[key]:
            if sess in session_to_split:
                raise ValueError(f"sesi {sess} dipakai di lebih dari satu split")
            session_to_split[sess] = name
    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for cls in d["classes"]:
        for p in list_images(directory / cls, d["extensions"]):
            m = pattern.match(p.name)
            if not m:
                raise ValueError(f"nama file tidak sesuai pola: {p.name}")
            person, session = int(m.group(2)), int(m.group(3))
            if session not in session_to_split:
                raise ValueError(f"sesi {session} ({p.name}) tidak masuk split mana pun")
            out[session_to_split[session]].append({
                "path": p.relative_to(root).as_posix(),
                "label": cls,
                "group": f"p{person}_s{session}",
            })
    return out


def check_no_overlap(splits: dict[str, list[dict]]) -> None:
    owner: dict[str, str] = {}
    for name, rows in splits.items():
        for r in rows:
            if r["path"] in owner:
                raise AssertionError(f"{r['path']} ada di {owner[r['path']]} dan {name}")
            owner[r["path"]] = name


def run(params: dict, root: Path = ROOT) -> dict[str, list[dict]]:
    d, s = params["data"], params["split"]
    raw_train = collect(root / d["raw_train_dir"], root, d["classes"], d["extensions"],
                        s["raw_group_regex"])
    v1_train, v1_val = split_by_group(raw_train, s["val_fraction"], s["seed"])
    if {r["group"] for r in v1_train} & {r["group"] for r in v1_val}:
        raise AssertionError("grup yang sama ada di train dan val v1")
    v1_test = collect(root / d["raw_test_dir"], root, d["classes"], d["extensions"],
                      s["raw_group_regex"])
    splits = {"v1_train": v1_train, "v1_val": v1_val, "v1_test": v1_test}
    new_dir = root / d["new_dir"]
    has_new = bool(list_images(new_dir, d["extensions"])) if new_dir.is_dir() else False
    if has_new or d.get("require_new", True):
        new = split_new(new_dir, root, params)
        splits.update({"new_train": new["train"], "new_val": new["val"], "new_test": new["test"]})
    else:
        print("INFO: data/new kosong, split foto kelompok dilewati (v1 saja).")
    check_no_overlap(splits)
    return splits


def write(splits: dict[str, list[dict]], out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, rows in splits.items():
        with open(out_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: r["path"]))
        per_class: dict[str, int] = defaultdict(int)
        for r in rows:
            per_class[r["label"]] += 1
        summary[name] = {"n": len(rows), "per_class": dict(sorted(per_class.items()))}
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    params = load_params()
    summary = write(run(params), ROOT / params["split"]["out_dir"])
    for name, info in summary.items():
        print(f"{name:10s} {info['n']:5d}  {info['per_class']}")


if __name__ == "__main__":
    main()
