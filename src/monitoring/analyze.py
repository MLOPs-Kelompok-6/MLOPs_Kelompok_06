"""Analisis drift data + kinerja model, dan keputusan pemicu retraining."""
from __future__ import annotations

import pandas as pd

from src.models.metrics import compute_metrics
from src.monitoring.stats import ks_test, psi


def feature_drift(ref: pd.DataFrame, cur: pd.DataFrame, cfg: dict) -> list[dict]:
    rows = []
    for feat in cfg["features"]:
        p = psi(ref[feat], cur[feat], cfg["psi_bins"])
        ks, pval = ks_test(ref[feat], cur[feat])
        rows.append({
            "feature": feat, "psi": p, "ks_stat": ks, "ks_pvalue": pval,
            "ref_mean": float(ref[feat].mean()), "cur_mean": float(cur[feat].mean()),
            "drift": bool(p > cfg["psi_threshold"]),
        })
    return rows


def performance(cur: pd.DataFrame, classes: list[str], reference_f1: float | None) -> dict | None:
    """F1-macro dari prediksi yang punya label sebenarnya. None jika tidak ada label."""
    if "label" not in cur or "true_label" not in cur:
        return None
    lab = cur.dropna(subset=["true_label"])
    if lab.empty:
        return None
    idx = {c: i for i, c in enumerate(classes)}
    m = compute_metrics([idx[x] for x in lab["true_label"]], [idx[x] for x in lab["label"]], classes)
    return {
        "n_labeled": len(lab), "f1_macro": m["f1_macro"], "accuracy": m["accuracy"],
        "f1_per_class": m["f1_per_class"], "confusion_matrix": m["confusion_matrix"],
        "reference_f1": reference_f1,
        "f1_drop": None if reference_f1 is None else float(reference_f1 - m["f1_macro"]),
    }


def decide(features: list[dict], perf: dict | None, n_samples: int, cfg: dict) -> dict:
    """Aturan pemicu: retraining jika (>= drift_share fitur PSI > ambang) ATAU (F1 turun > ambang)."""
    share = sum(f["drift"] for f in features) / max(1, len(features))
    data_drift = share >= cfg["drift_share_threshold"]
    f1_drop = perf["f1_drop"] if perf else None
    perf_drop = f1_drop is not None and f1_drop > cfg["f1_drop_threshold"]
    reasons = []
    if data_drift:
        reasons.append(f"data drift: {share:.0%} fitur PSI > {cfg['psi_threshold']}")
    if perf_drop:
        reasons.append(f"kinerja turun {f1_drop * 100:.1f} poin (> {cfg['f1_drop_threshold'] * 100:.0f})")
    if n_samples < cfg["min_samples"]:
        action = "insufficient_data"
        reasons = [f"data baru {n_samples} < {cfg['min_samples']}: belum cukup untuk memutuskan"]
    else:
        action = "retrain" if (data_drift or perf_drop) else "no_action"
    return {"action": action, "data_drift": data_drift, "drift_share": share,
            "performance_drop": perf_drop, "reasons": reasons}


def analyze(ref: pd.DataFrame, cur: pd.DataFrame, cfg: dict, classes: list[str],
            reference_f1: float | None) -> dict:
    feats = feature_drift(ref, cur, cfg)
    perf = performance(cur, classes, reference_f1)
    return {"n_reference": len(ref), "n_current": len(cur), "features": feats,
            "performance": perf, "decision": decide(feats, perf, len(cur), cfg)}
