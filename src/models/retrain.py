"""K7: retraining v2 (challenger), perbandingan dengan v1 (champion), dan promosi.

    python -m src.models.retrain train            # latih v2, daftarkan @challenger, tulis laporan v1 vs v2
    python -m src.models.retrain train --auto-promote   # sama, lalu langsung promosi bila lolos kriteria
    python -m src.models.retrain promote          # promosikan challenger (hanya jika laporan menyatakan lolos)
    python -m src.models.retrain train --smoke    # uji cepat: data kecil, 1 epoch, tanpa registry
Setelah promosi, panggil POST /reload pada API; /health akan menampilkan versi baru.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import mlflow
import mlflow.pytorch
from mlflow import MlflowClient

from src.data.common import ROOT, load_params
from src.features.dataset import make_retrain_loaders
from src.models.evaluate import evaluate_loader
from src.models.metrics import f1_macro_from_cm, sum_confusion
from src.models.promotion import decide_promotion, render_comparison_md
from src.models.register import promote_challenger, register_with_alias
from src.models.train import get_device, train_one_run
from src.models.utils import data_version


def scores_for(model, v1_test, new_test, device, classes) -> dict:
    a = evaluate_loader(model, v1_test, device, classes)
    b = evaluate_loader(model, new_test, device, classes)
    return {
        "v1_test_f1": a["f1_macro"], "v1_test_acc": a["accuracy"],
        "new_test_f1": b["f1_macro"], "new_test_acc": b["accuracy"],
        "combined_f1": f1_macro_from_cm(sum_confusion(a["confusion_matrix"], b["confusion_matrix"])),
        "n_v1_test": len(v1_test.dataset), "n_new_test": len(new_test.dataset),
    }


def champion_config(client: MlflowClient, name: str, alias: str):
    """Konfigurasi training champion dibaca dari run MLflow-nya (arsitektur dan hiperparameter yang sama)."""
    mv = client.get_model_version_by_alias(name, alias)
    p = client.get_run(mv.run_id).data.params
    cfg = {
        "arch": p["arch"], "weight_decay": float(p["weight_decay"]), "dropout": float(p["dropout"]),
        "freeze_backbone": p["freeze_backbone"] == "True", "img_size": int(p["img_size"]),
    }
    return mv, cfg


def run_links(client: MlflowClient, run_ids: dict[str, str]) -> dict:
    base = os.environ.get("MLFLOW_TRACKING_URI", "")
    if not base.startswith("http"):
        return {}
    out = {}
    for label, rid in run_ids.items():
        out[label] = f"{base.rstrip('/')}/#/experiments/{client.get_run(rid).info.experiment_id}/runs/{rid}"
    return out


def cmd_train(params: dict, smoke: bool, auto_promote: bool) -> int:
    mlf, r, classes = params["mlflow"], params["retrain"], params["data"]["classes"]
    name, champ_alias, chall_alias = mlf["registered_model_name"], mlf["alias_champion"], mlf["alias_challenger"]
    client, device = MlflowClient(), get_device()

    mv, cfg = champion_config(client, name, champ_alias)
    print(f"Champion: {name} v{mv.version} ({cfg['arch']}) | device: {device}")
    champion_model = mlflow.pytorch.load_model(f"models:/{name}@{champ_alias}", map_location="cpu")

    loaders = make_retrain_loaders(
        params, img_size=cfg["img_size"] if not smoke else 64, max_per_class=4 if smoke else None
    )
    train_l, val_l, v1_test, new_test = loaders
    print(f"Data: train {len(train_l.dataset)}, val {len(val_l.dataset)}, "
          f"uji v1 {len(v1_test.dataset)}, uji foto kelompok {len(new_test.dataset)}")

    champ_scores = scores_for(champion_model.to(device), v1_test, new_test, device, classes)
    print(f"v{mv.version} (champion): F1 foto kelompok={champ_scores['new_test_f1']:.4f}, "
          f"F1 uji v1={champ_scores['v1_test_f1']:.4f}")

    train_cfg = {**cfg, "lr": r["lr"], "augment": r["augment"], "new_repeat": r["new_repeat"],
                 "init_from": f"{name}@{champ_alias} v{mv.version}"}
    mlflow.set_experiment(mlf["experiment_name"] + ("-smoke" if smoke else ""))
    init = mlflow.pytorch.load_model(f"models:/{name}@{champ_alias}", map_location="cpu")
    res = train_one_run(
        train_cfg, params, (train_l, val_l, None), f"v2-retrain-from-v{mv.version}",
        pretrained=False, epochs=1 if smoke else r["epochs"], init_model=init,
        extra_tags={"stage": "retrain", "parent_model_version": str(mv.version),
                    "new_data_version": data_version(ROOT, "data/new.dvc")},
    )
    challenger_model = mlflow.pytorch.load_model(res["model_uri"]).to(device)
    chall_scores = scores_for(challenger_model, v1_test, new_test, device, classes)

    decision = decide_promotion(champ_scores, chall_scores, r)
    version = None
    if not smoke:
        version = register_with_alias(
            res["model_uri"], name, chall_alias,
            tags={"run_id": res["run_id"], "parent_version": str(mv.version),
                  "promote_decision": str(decision["promote"])},
        )
    report = {
        "champion": {"version": str(mv.version), "run_id": mv.run_id, "scores": champ_scores},
        "challenger": {"version": version or "smoke", "run_id": res["run_id"], "scores": chall_scores},
        "criteria": {"min_gain_new": r["min_gain_new"], "max_drop_v1": r["max_drop_v1"]},
        "decision": decision, "promoted": False,
    }
    for k, v in (("new_test_f1_macro", chall_scores["new_test_f1"]),
                 ("v1_test_f1_macro", chall_scores["v1_test_f1"]),
                 ("combined_f1_macro", chall_scores["combined_f1"])):
        client.log_metric(res["run_id"], k, v)
    client.set_tag(res["run_id"], "promotion_decision", "promote" if decision["promote"] else "keep_champion")
    client.log_dict(res["run_id"], report, "v1_vs_v2.json")

    links = run_links(client, {f"v{mv.version} (champion)": mv.run_id, f"v{version} (challenger)": res["run_id"]})
    suffix = "_smoke" if smoke else ""
    json_path = ROOT / r["report_json"].replace(".json", f"{suffix}.json")
    md_path = ROOT / r["report_md"].replace(".md", f"{suffix}.md")
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_comparison_md(report, links), encoding="utf-8")

    print("\n" + render_comparison_md(report, links))
    print(f"Laporan: {json_path.relative_to(ROOT)}, {md_path.relative_to(ROOT)}")
    if smoke:
        return 0
    if decision["promote"] and auto_promote:
        return cmd_promote(params)
    if decision["promote"]:
        print(f"Challenger v{version} lolos. Promosikan dengan: python -m src.models.retrain promote")
    else:
        print(f"Challenger v{version} TIDAK lolos: champion v{mv.version} tetap dipakai.")
    return 0


def cmd_promote(params: dict) -> int:
    mlf, r = params["mlflow"], params["retrain"]
    path = ROOT / r["report_json"]
    if not path.exists():
        sys.exit(f"{path.relative_to(ROOT)} tidak ada. Jalankan 'retrain train' dulu.")
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report["decision"]["promote"]:
        sys.exit("Ditolak: laporan evaluasi menyatakan challenger TIDAK lolos kriteria promosi.")
    if report.get("promoted"):
        sys.exit("Challenger pada laporan ini sudah dipromosikan.")
    result = promote_challenger(
        mlf["registered_model_name"], mlf["alias_champion"], mlf["alias_challenger"],
        r["alias_previous"], expected_version=report["challenger"]["version"],
    )
    report["promoted"], report["promotion"] = True, result
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DIPROMOSIKAN: v{result['new_champion']} sekarang @{mlf['alias_champion']} "
          f"(champion lama v{result['old_champion']} -> @{r['alias_previous']}).")
    print("Panggil POST http://localhost:8000/reload lalu cek GET /health.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["train", "promote"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--auto-promote", action="store_true")
    a = ap.parse_args()
    params = load_params()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI") or params["mlflow"]["tracking_uri"])
    return cmd_train(params, a.smoke, a.auto_promote) if a.command == "train" else cmd_promote(params)


if __name__ == "__main__":
    sys.exit(main())
