"""Validasi data (K1): file corrupt, mode warna, ukuran, struktur kelas, nama file, duplikat."""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

from src.data.common import ROOT, list_images, load_params, sha256_file


def check_image(path: Path, min_side: int, allowed_modes: list[str]) -> tuple[list[str], dict | None]:
    """Cek satu gambar. Mengembalikan (daftar error, info)."""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:  # verify() membuat objek tidak bisa dipakai lagi
            img.load()
            mode, size = img.mode, img.size
    except Exception as exc:  # noqa: BLE001 - semua kegagalan baca = file corrupt
        return [f"corrupt: {type(exc).__name__}: {exc}"], None
    errors = []
    if mode not in allowed_modes:
        errors.append(f"mode {mode} tidak diizinkan (boleh: {allowed_modes})")
    if min(size) < min_side:
        errors.append(f"ukuran {size} lebih kecil dari {min_side}px")
    return errors, {"mode": mode, "size": list(size)}


def validate_set(
    name: str,
    directory: Path,
    root: Path,
    classes: list[str],
    extensions: list[str],
    min_side: int,
    allowed_modes: list[str],
    filename_pattern: str | None = None,
    allow_empty: bool = False,
) -> tuple[dict, dict[str, str]]:
    """Validasi satu set data. Mengembalikan (laporan, {path_relatif: sha256})."""
    errors: list[str] = []
    warnings: list[str] = []
    per_class: dict[str, int] = {}
    hashes: dict[str, str] = {}
    modes: dict[str, int] = defaultdict(int)
    pattern = re.compile(filename_pattern) if filename_pattern else None

    if not directory.is_dir():
        report = {"n_images": 0, "per_class": {}, "modes": {}, "warnings": [],
                  "errors": [f"folder tidak ditemukan: {directory.relative_to(root)}"]}
        return report, hashes

    # struktur folder harus persis sama dengan daftar kelas
    subdirs = sorted(d.name for d in directory.iterdir() if d.is_dir() and not d.name.startswith("."))
    for extra in sorted(set(subdirs) - set(classes)):
        errors.append(f"folder kelas tidak dikenal: {extra}")
    for loose in list_images(directory, extensions):
        if loose.parent == directory:
            errors.append(f"gambar di luar folder kelas: {loose.name}")

    for cls in classes:
        class_dir = directory / cls
        images = list_images(class_dir, extensions) if class_dir.is_dir() else []
        per_class[cls] = len(images)
        if not images and not allow_empty:
            errors.append(f"kelas '{cls}' kosong atau folder tidak ada")
        for img_path in images:
            rel = img_path.relative_to(root).as_posix()
            img_errors, info = check_image(img_path, min_side, allowed_modes)
            errors.extend(f"{rel}: {e}" for e in img_errors)
            if info:
                modes[info["mode"]] += 1
                hashes[rel] = sha256_file(img_path)
            if pattern is not None:
                m = pattern.match(img_path.name)
                if not m:
                    errors.append(f"{rel}: nama file tidak sesuai pola")
                elif m.group(1) != cls:
                    errors.append(f"{rel}: kelas pada nama file ({m.group(1)}) != folder ({cls})")

    counts = list(per_class.values())
    if allow_empty and sum(counts) == 0:
        warnings.append("set ini belum berisi gambar (diizinkan: require_new=false)")
    if counts and min(counts) > 0 and max(counts) / min(counts) > 1.5:
        warnings.append(f"kelas tidak seimbang: {per_class}")

    report = {
        "n_images": sum(counts),
        "per_class": per_class,
        "modes": dict(modes),
        "warnings": warnings,
        "errors": errors,
    }
    return report, hashes


def find_duplicates(hashes_by_set: dict[str, dict[str, str]]) -> tuple[list[str], list[str]]:
    """Duplikat persis (hash sama). Lintas set = error (kebocoran), dalam set = warning."""
    seen: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for set_name, hashes in hashes_by_set.items():
        for rel, digest in hashes.items():
            seen[digest].append((set_name, rel))
    errors, warnings = [], []
    for items in seen.values():
        if len(items) < 2:
            continue
        paths = [rel for _, rel in items]
        if len({s for s, _ in items}) > 1:
            errors.append(f"duplikat lintas set: {paths}")
        else:
            warnings.append(f"duplikat dalam set: {paths}")
    return errors, warnings


def run(params: dict, root: Path = ROOT) -> dict:
    d, v = params["data"], params["validate"]
    common = {
        "root": root, "classes": d["classes"], "extensions": d["extensions"],
        "min_side": v["min_side"], "allowed_modes": v["allowed_modes"],
    }
    sets = {
        "raw_train": (root / d["raw_train_dir"], None),
        "raw_test": (root / d["raw_test_dir"], None),
        "new": (root / d["new_dir"], v["new_filename_pattern"]),
    }
    reports, hashes_by_set = {}, {}
    for name, (directory, pattern) in sets.items():
        allow_empty = name == "new" and not d.get("require_new", True)
        reports[name], hashes_by_set[name] = validate_set(
            name, directory, filename_pattern=pattern, allow_empty=allow_empty, **common
        )
    dup_errors, dup_warnings = find_duplicates(hashes_by_set)
    n_errors = sum(len(r["errors"]) for r in reports.values()) + len(dup_errors)
    return {
        "ok": n_errors == 0,
        "n_errors": n_errors,
        "sets": reports,
        "duplicates": {"errors": dup_errors, "warnings": dup_warnings},
    }


def main() -> int:
    params = load_params()
    result = run(params)
    out = ROOT / params["validate"]["report_path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    for name, r in result["sets"].items():
        print(f"[{name}] {r['n_images']} gambar, per kelas {r['per_class']}, mode {r['modes']}")
        for msg in r["warnings"]:
            print(f"  WARNING: {msg}")
        for msg in r["errors"][:20]:
            print(f"  ERROR: {msg}")
        if len(r["errors"]) > 20:
            print(f"  ... dan {len(r['errors']) - 20} error lain (lihat {out.name})")
    for msg in result["duplicates"]["errors"]:
        print(f"  ERROR: {msg}")
    print("VALID" if result["ok"] else f"GAGAL: {result['n_errors']} error")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
