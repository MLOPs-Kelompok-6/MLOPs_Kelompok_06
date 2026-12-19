"""K6: laporan drift data + kinerja model, dan keputusan retraining.

    python -m src.monitoring.run_monitoring                # dari log prediksi API
    python -m src.monitoring.run_monitoring --source manifest   # fitur saja, langsung dari foto
Kode keluar: 0 normal; 2 jika --fail-on-trigger dan keputusan = retrain.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from src.data.common import ROOT, load_params
from src.features.image_io import load_rgb
from src.monitoring.analyze import analyze
from src.monitoring.image_features import image_features
from src.monitoring.logs import attach_labels, label_map, load_prediction_log, select_model_version
from src.monitoring.render import evidently_html, plot_distributions

NEW_MANIFESTS = ["new_train.csv", "new_val.csv", "new_test.csv"]


def reference_f1_from_summary(params: dict) -> float | None:
    cfg = params["monitoring"]
    if cfg.get("reference_f1") is not None:
        return float(cfg["reference_f1"])
    path = ROOT / "reports" / "experiments_summary.json"
    if not path.exists():
        return None
    return float(json.loads(path.read_text(encoding="utf-8"))["test"]["test_f1_macro"])


def features_from_manifests(manifests: list[Path], root: Path) -> pd.DataFrame:
    import csv

    rows = []
    for m in manifests:
        with open(m, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append({"path": r["path"], "true_label": r["label"],
                             **image_features(load_rgb(root / r["path"]))})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["logs", "manifest"], default="logs")
    ap.add_argument("--logs", default=None, help="path log prediksi (default dari params)")
    ap.add_argument("--model-version", default=None, help="default: versi terbaru di log")
    ap.add_argument("--fail-on-trigger", action="store_true")
    args = ap.parse_args()

    params = load_params()
    cfg, classes = params["monitoring"], params["data"]["classes"]
    split_dir = ROOT / params["split"]["out_dir"]
    manifests = [split_dir / m for m in NEW_MANIFESTS if (split_dir / m).exists()]
    ref = pd.read_csv(ROOT / cfg["reference_csv"])

    if args.source == "logs":
        cur = load_prediction_log(ROOT / (args.logs or cfg["logs_path"]))
        cur = select_model_version(cur, args.model_version)
        cur = attach_labels(cur, label_map(manifests, ROOT)) if manifests else cur
        version = str(cur["model_version"].iloc[0]) if len(cur) else "?"
    else:
        if not manifests:
            sys.exit("Tidak ada manifest foto kelompok (data/splits/new_*.csv). Jalankan dvc repro dulu.")
        cur, version = features_from_manifests(manifests, ROOT), "n/a"

    ref_f1 = reference_f1_from_summary(params)
    result = analyze(ref, cur, cfg, classes, ref_f1)
    result.update({"source": args.source, "model_version": version})

    out_dir = ROOT / cfg["report_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "drift_report.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_distributions(ref, cur, cfg["features"], out_dir / "feature_distributions.png")
    has_ev = evidently_html(ref, cur, cfg["features"], out_dir / "evidently_drift.html")

    print(f"Sumber: {args.source} | model v{version} | referensi {result['n_reference']} | "
          f"baru {result['n_current']}")
    for f in result["features"]:
        mark = "DRIFT" if f["drift"] else "ok"
        print(f"  {f['feature']:<11} PSI={f['psi']:.3f}  KS={f['ks_stat']:.3f} "
              f"(p={f['ks_pvalue']:.3g})  [{mark}]")
    perf = result["performance"]
    if perf:
        drop = "" if perf["f1_drop"] is None else f" (turun {perf['f1_drop'] * 100:.1f} poin dari {perf['reference_f1']:.3f})"
        print(f"Kinerja: F1-macro={perf['f1_macro']:.3f}, acc={perf['accuracy']:.3f}, "
              f"n={perf['n_labeled']}{drop}")
    d = result["decision"]
    print(f"KEPUTUSAN: {d['action'].upper()}  {'; '.join(d['reasons'])}")
    print(f"Laporan: {out_dir.relative_to(ROOT)}/ (JSON, PNG{', HTML Evidently' if has_ev else ''})")
    return 2 if (args.fail_on_trigger and d["action"] == "retrain") else 0


if __name__ == "__main__":
    sys.exit(main())
