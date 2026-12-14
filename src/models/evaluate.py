"""Evaluasi model pada sebuah DataLoader."""
from __future__ import annotations

import torch
from torch import nn

from src.models.metrics import compute_metrics


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader, device, classes: list[str]) -> dict:
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    y_true: list[int] = []
    y_pred: list[int] = []
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item()
        y_true += y.cpu().tolist()
        y_pred += logits.argmax(1).cpu().tolist()
    metrics = compute_metrics(y_true, y_pred, classes)
    metrics["loss"] = total_loss / max(1, len(y_true))
    return metrics
