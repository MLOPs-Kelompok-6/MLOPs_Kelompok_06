"""Metrik evaluasi (tanpa dependensi torch). Metrik utama proyek: F1-macro."""
from __future__ import annotations

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def compute_metrics(y_true: list[int], y_pred: list[int], classes: list[str]) -> dict:
    labels = list(range(len(classes)))
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_per_class": {c: float(f) for c, f in zip(classes, per_class)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def f1_macro_from_cm(cm: list[list[int]]) -> float:
    """F1-macro dari confusion matrix (baris = aktual, kolom = prediksi). Bisa dijumlahkan lintas set."""
    n = len(cm)
    scores = []
    for k in range(n):
        tp = cm[k][k]
        fp = sum(cm[i][k] for i in range(n)) - tp
        fn = sum(cm[k]) - tp
        denom = 2 * tp + fp + fn
        scores.append(0.0 if denom == 0 else 2 * tp / denom)
    return sum(scores) / n


def sum_confusion(*cms: list[list[int]]) -> list[list[int]]:
    n = len(cms[0])
    return [[sum(cm[i][j] for cm in cms) for j in range(n)] for i in range(n)]


def save_confusion_matrix_png(cm: list[list[int]], classes: list[str], path: str, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(title)
    for i, row in enumerate(cm):
        for j, v in enumerate(row):
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if v > max(map(max, cm)) / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
