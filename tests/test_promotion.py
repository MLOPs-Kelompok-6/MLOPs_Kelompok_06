import pytest

from src.models.metrics import compute_metrics, f1_macro_from_cm, sum_confusion
from src.models.promotion import decide_promotion, render_comparison_md

CFG = {"min_gain_new": 0.05, "max_drop_v1": 0.01}


def scores(new_f1, v1_f1):
    return {"new_test_f1": new_f1, "v1_test_f1": v1_f1}


def test_promote_when_both_criteria_pass():
    d = decide_promotion(scores(0.60, 1.0), scores(0.90, 0.995), CFG)
    assert d["promote"] and d["gain_ok"] and d["drop_ok"]


def test_reject_when_gain_too_small():
    d = decide_promotion(scores(0.80, 1.0), scores(0.83, 1.0), CFG)
    assert not d["promote"] and not d["gain_ok"] and d["drop_ok"]


def test_reject_when_v1_regresses():
    d = decide_promotion(scores(0.60, 1.0), scores(0.95, 0.97), CFG)
    assert not d["promote"] and d["gain_ok"] and not d["drop_ok"]


def test_boundaries_are_inclusive():
    # tepat naik 5 poin dan tepat turun 1 poin (galat floating point tidak boleh menggagalkan)
    d = decide_promotion(scores(0.80, 1.0), scores(0.85, 0.99), CFG)
    assert d["promote"]


def test_challenger_worse_everywhere():
    assert not decide_promotion(scores(0.9, 1.0), scores(0.7, 0.9), CFG)["promote"]


def test_f1_from_confusion_matrix_matches_sklearn():
    y_true = [0, 0, 1, 1, 2, 2, 2, 0]
    y_pred = [0, 1, 1, 1, 2, 0, 2, 0]
    m = compute_metrics(y_true, y_pred, ["a", "b", "c"])
    assert f1_macro_from_cm(m["confusion_matrix"]) == pytest.approx(m["f1_macro"])


def test_combined_f1_equals_f1_on_concatenation():
    t1, p1 = [0, 1, 2, 2], [0, 1, 1, 2]
    t2, p2 = [0, 0, 1, 2], [1, 0, 1, 0]
    c = ["a", "b", "c"]
    a, b = compute_metrics(t1, p1, c), compute_metrics(t2, p2, c)
    whole = compute_metrics(t1 + t2, p1 + p2, c)
    combined = f1_macro_from_cm(sum_confusion(a["confusion_matrix"], b["confusion_matrix"]))
    assert combined == pytest.approx(whole["f1_macro"])


def test_render_comparison_md():
    ch = {"version": "1", "scores": {"new_test_f1": 0.5, "new_test_acc": 0.6, "v1_test_f1": 1.0,
                                     "v1_test_acc": 1.0, "combined_f1": 0.9}}
    cr = {"version": "2", "scores": {"new_test_f1": 0.9, "new_test_acc": 0.9, "v1_test_f1": 0.995,
                                     "v1_test_acc": 0.995, "combined_f1": 0.97}}
    report = {"champion": ch, "challenger": cr,
              "decision": decide_promotion(ch["scores"], cr["scores"], CFG)}
    md = render_comparison_md(report, {"v1": "http://x/1"})
    assert "v1 (champion)" in md and "v2 (challenger)" in md and "+40.0 poin" in md
    assert "DIPROMOSIKAN" in md and "http://x/1" in md
