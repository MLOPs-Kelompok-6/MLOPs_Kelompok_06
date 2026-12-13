"""Fungsi bersama untuk validasi dan split data."""
from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_params(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "params.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def list_images(directory: str | Path, extensions: list[str]) -> list[Path]:
    """Semua file gambar di bawah `directory`, terurut agar hasil deterministik."""
    exts = {e.lower() for e in extensions}
    return sorted(
        p for p in Path(directory).rglob("*") if p.is_file() and p.suffix.lower() in exts
    )


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()
