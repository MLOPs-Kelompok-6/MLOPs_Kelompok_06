"""K2-K3: jalankan eksperimen (baseline + tuning Optuna bersarang), pilih model terbaik,
uji pada data uji v1, lalu daftarkan sebagai @champion bila lolos ambang.

Pemakaian:
    python -m src.models.run_experiments            # penuh (>= 10 run)
    python -m src.models.run_experiments --smoke    # uji cepat tanpa unduh bobot, tanpa registry
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import mlflow
import optuna
import torch
from mlflow import MlflowClient

from src.data.common import ROOT, load_params
from src.features.dataset import make_loaders
from src.models.evaluate import evaluate_loader
from src.models.metrics import save_confusion_matrix_png
from src.models.register import passes_threshold, register_with_alias
from src.models.train import get_device, train_one_run


def suggest_cfg(trial: optuna.Trial, arch: str) -> dict:
    return {
        "arch": arch,
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5),
        "freeze_backbone": trial.suggest_categorical("freeze_backbone", [True, False]),
    }


def run_all(params: dict, loaders, smoke: bool) -> list[dict]:
    ex, t = params["experiments"], params["train"]
    pretrained = not smoke
    epochs = 1 if smoke else t["epochs"]
    n_trials = 1 if smoke else ex["n_trials"]
    results: list[dict] = []

    with mlflow.start_run(run_name="v1-experiments"):
        results.append(train_one_run(
            ex["baseline"], params, loaders, "simple_cnn-baseline", nested=True,
            pretrained=False, epochs=epochs, extra_tags={"stage": "baseline"},
        ))
        for arch in ex["tuned_archs"]:
            with mlflow.start_run(run_name=f"tuning-{arch}", nested=True):
                study = optuna.create_study(
                    direction="maximize", sampler=optuna.samplers.TPESampler(seed=t["seed"])
                )

                def objective(trial: optuna.Trial, arch: str = arch) -> float:
                    cfg = suggest_cfg(trial, arch)
                    res = train_one_run(
                        cfg, params, loaders, f"{arch}-trial{trial.number}", nested=True,
                        pretrained=pretrained, epochs=epochs,
                        extra_tags={"stage": "tuning", "optuna_trial": str(trial.number)},
                    )
                    results.append(res)
                    return res["val_f1_macro"]

                study.optimize(objective, n_trials=n_trials)
                mlflow.log_metric("best_val_f1_macro", study.best_value)
                mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
    return results


def evaluate_and_register(params: dict, best: dict, test_loader, register: bool) -> dict:
    """Uji model terbaik pada data uji, log ke run-nya, lalu daftarkan jika lolos ambang."""
    classes, mlf = params["data"]["classes"], params["mlflow"]
    device = get_device()
    model = mlflow.pytorch.load_model(best["model_uri"]).to(device)
    test = evaluate_loader(model, test_loader, device, classes)

    client = MlflowClient()
    client.log_metric(best["run_id"], "test_f1_macro", test["f1_macro"])
    client.log_metric(best["run_id"], "test_acc", test["accuracy"])
    with tempfile.TemporaryDirectory() as tmp:
        png = str(Path(tmp) / "confusion_matrix_test.png")
        save_confusion_matrix_png(test["confusion_matrix"], classes, png, "Uji v1")
        client.log_artifact(best["run_id"], png)

    threshold = params["train"]["min_f1_v1"]
    ok = passes_threshold(test["f1_macro"], threshold)
    version = None
    if register and ok:
        version = register_with_alias(
            best["model_uri"], mlf["registered_model_name"], mlf["alias_champion"],
            tags={"run_id": best["run_id"], "test_f1_macro": f"{test['f1_macro']:.4f}"},
        )
    return {"test_f1_macro": test["f1_macro"], "test_acc": test["accuracy"],
            "threshold": threshold, "passes_threshold": ok, "registered_version": version}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="uji cepat: data kecil, 1 epoch, tanpa registry")
    args = ap.parse_args()

    params = load_params()
    mlf = params["mlflow"]
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI") or mlf["tracking_uri"])
    mlflow.set_experiment(mlf["experiment_name"] + ("-smoke" if args.smoke else ""))
    print(f"device: {get_device()} | torch {torch.__version__}")

    loaders = make_loaders(
        params, "v1", max_per_class=8 if args.smoke else None,
        img_size=64 if args.smoke else None,
    )
    results = run_all(params, loaders, args.smoke)
    best = max(results, key=lambda r: r["val_f1_macro"])
    print(f"\n{len(results)} run selesai. Terbaik: {best['run_name']} "
          f"(val F1-macro={best['val_f1_macro']:.4f})")

    outcome = evaluate_and_register(params, best, loaders[2], register=not args.smoke)
    print(f"Uji v1: F1-macro={outcome['test_f1_macro']:.4f} (ambang {outcome['threshold']})")
    if outcome["registered_version"]:
        print(f"Terdaftar: {mlf['registered_model_name']} v{outcome['registered_version']} "
              f"-> @{mlf['alias_champion']}")
    elif not args.smoke:
        print("Belum lolos ambang -> tidak didaftarkan. Perbaiki konfigurasi lalu jalankan ulang.")

    summary = {
        "n_runs": len(results),
        "runs": [{k: r[k] for k in ("run_id", "run_name", "cfg", "val_f1_macro", "val_acc")}
                 for r in results],
        "best": {k: best[k] for k in ("run_id", "run_name", "cfg", "val_f1_macro")},
        "test": outcome,
    }
    out = ROOT / "reports" / ("experiments_summary_smoke.json" if args.smoke
                              else "experiments_summary.json")
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Ringkasan: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
