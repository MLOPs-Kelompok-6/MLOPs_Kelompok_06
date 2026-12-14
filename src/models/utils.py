"""Utilitas pelacakan: versi data (hash DVC) dan git commit."""
from __future__ import annotations

import subprocess
from pathlib import Path

import yaml

from src.data.common import ROOT


def git_commit(root: Path = ROOT) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:  # noqa: BLE001 - git tidak tersedia / bukan repo git
        return "unknown"


def data_version(root: Path = ROOT, dvc_file: str = "data/raw.dvc") -> str:
    """md5 folder data dari file .dvc; 'unversioned' jika belum di-`dvc add`."""
    path = root / dvc_file
    if not path.exists():
        return "unversioned"
    meta = yaml.safe_load(path.read_text(encoding="utf-8"))
    return str(meta["outs"][0]["md5"])
