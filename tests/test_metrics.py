import pytest

pytest.importorskip("sklearn")

from src.models.metrics import compute_metrics

CLASSES = ["paper", "rock", "scissors"]


def test_perfect_prediction():
    m = compute_metrics([0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 1, 2], CLASSES)
    assert m["f1_macro"] == 1.0
    assert m["accuracy"] == 1.0
    assert m["confusion_matrix"] == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]


def test_f1_macro_penalizes_missed_class():
    # kelas 2 tidak pernah diprediksi benar -> F1-macro jauh di bawah akurasi
    m = compute_metrics([0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 0, 0], CLASSES)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["f1_macro"] < m["accuracy"]
    assert m["f1_per_class"]["scissors"] == 0.0


def test_class_without_prediction_does_not_crash():
    m = compute_metrics([0, 1], [0, 0], CLASSES)
    assert 0.0 <= m["f1_macro"] <= 1.0
