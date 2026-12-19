"""Keluaran laporan: plot distribusi, HTML Evidently, dan ringkasan JSON."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def plot_distributions(ref: pd.DataFrame, cur: pd.DataFrame, features: list[str], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(features)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))
    for ax, feat in zip(axes.ravel(), features):
        ax.hist(ref[feat], bins=30, alpha=0.55, density=True, label="referensi (train v1)")
        ax.hist(cur[feat], bins=30, alpha=0.55, density=True, label="produksi (baru)")
        ax.set_title(feat)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evidently_html(ref: pd.DataFrame, cur: pd.DataFrame, features: list[str], path: Path) -> bool:
    """Laporan drift Evidently (>= 0.7). Gagal tidak menggagalkan monitoring."""
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except ImportError:
        return False
    snapshot = Report([DataDriftPreset()]).run(
        current_data=cur[features].copy(), reference_data=ref[features].copy()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(path))
    return True
