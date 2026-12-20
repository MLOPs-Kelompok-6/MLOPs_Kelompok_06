"""Satu run training yang dilacak MLflow (parameter, metrik per epoch, artefak, model)."""
from __future__ import annotations

import copy
import random
import tempfile
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import yaml
from torch import nn

from src.models.architectures import build_model, set_train_mode
from src.models.evaluate import evaluate_loader
from src.models.metrics import save_confusion_matrix_png
from src.models.utils import data_version, git_commit


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_run(cfg: dict, params: dict, loaders, run_name: str, nested: bool = False,
                  pretrained: bool = True, epochs: int | None = None,
                  extra_tags: dict | None = None, init_model: nn.Module | None = None) -> dict:
    """Latih satu konfigurasi. `cfg`: arch, lr, weight_decay, dropout, freeze_backbone
    (kunci tambahan seperti img_size/augment ikut dicatat dan menimpa nilai default params).
    `init_model`: bila diberikan, training dilanjutkan dari bobot model ini (fine-tuning)."""
    t, classes = params["train"], params["data"]["classes"]
    epochs = epochs or t["epochs"]
    train_loader, val_loader, _ = loaders
    device = get_device()
    set_seed(t["seed"])

    with mlflow.start_run(run_name=run_name, nested=nested) as run:
        mlflow.log_params({
            "epochs": epochs, "batch_size": t["batch_size"], "img_size": t["img_size"],
            "augment": t["augment"], "seed": t["seed"], "pretrained": pretrained,
            "device": str(device), "n_train": len(train_loader.dataset),
            "n_val": len(val_loader.dataset),
            **cfg,
        })
        mlflow.set_tags({"git_commit": git_commit(), "data_version": data_version(),
                         **(extra_tags or {})})
        mlflow.log_dict({"classes": classes}, "classes.json")
        mlflow.log_text(yaml.safe_dump(params, allow_unicode=True), "params.yaml")

        if init_model is not None:
            model = init_model.to(device)
        else:
            model = build_model(cfg["arch"], len(classes), pretrained, cfg["dropout"],
                                cfg["freeze_backbone"]).to(device)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg["lr"], weight_decay=cfg["weight_decay"],
        )
        criterion = nn.CrossEntropyLoss()

        best_f1, best_epoch, best_state = -1.0, 0, None
        for epoch in range(epochs):
            set_train_mode(model, cfg["arch"], cfg["freeze_backbone"])
            loss_sum, correct, seen = 0.0, 0, 0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(y)
                correct += (logits.argmax(1) == y).sum().item()
                seen += len(y)
            val = evaluate_loader(model, val_loader, device, classes)
            mlflow.log_metrics({
                "train_loss": loss_sum / seen, "train_acc": correct / seen,
                "val_loss": val["loss"], "val_acc": val["accuracy"],
                "val_f1_macro": val["f1_macro"],
            }, step=epoch)
            if val["f1_macro"] > best_f1:
                best_f1, best_epoch = val["f1_macro"], epoch
                best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        val = evaluate_loader(model, val_loader, device, classes)
        mlflow.log_metrics({"best_val_f1_macro": val["f1_macro"], "best_epoch": best_epoch})
        with tempfile.TemporaryDirectory() as tmp:
            png = str(Path(tmp) / "confusion_matrix_val.png")
            save_confusion_matrix_png(val["confusion_matrix"], classes, png, "Validasi")
            mlflow.log_artifact(png)
        mlflow.log_dict({"per_class_f1": val["f1_per_class"],
                         "confusion_matrix": val["confusion_matrix"]}, "val_report.json")

        model.to("cpu")
        info = mlflow.pytorch.log_model(model, artifact_path="model")
        return {
            "run_id": run.info.run_id, "run_name": run_name, "cfg": cfg,
            "val_f1_macro": val["f1_macro"], "val_acc": val["accuracy"],
            "model_uri": info.model_uri,
        }
