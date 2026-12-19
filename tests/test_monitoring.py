import json

import numpy as np
import pandas as pd
import pytest

from src.data.common import sha256_file
from src.data.split import run as run_split
from src.data.split import write as write_split
from src.monitoring.analyze import analyze, decide, performance
from src.monitoring.logs import attach_labels, label_map, load_prediction_log, select_model_version
from src.monitoring.reference import build_reference
from src.monitoring.stats import ks_test, psi

CLASSES = ["paper", "rock", "scissors"]
CFG = {
    "features": ["brightness", "contrast"], "psi_bins": 10, "psi_threshold": 0.2,
    "drift_share_threshold": 0.5, "f1_drop_threshold": 0.05, "min_samples": 30,
}


def make_df(brightness_mu, contrast_mu, n=200, seed=0, labels=None):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "brightness": rng.normal(brightness_mu, 10, n),
        "contrast": rng.normal(contrast_mu, 5, n),
    })
    if labels is not None:
        df["true_label"], df["label"] = labels
    return df


def test_psi_same_distribution_is_small():
    rng = np.random.default_rng(1)
    assert psi(rng.normal(0, 1, 2000), rng.normal(0, 1, 2000)) < 0.05


def test_psi_detects_shift():
    rng = np.random.default_rng(1)
    assert psi(rng.normal(0, 1, 2000), rng.normal(2, 1, 500)) > 0.2


def test_psi_constant_reference():
    assert psi([5.0] * 50, [5.0] * 20) == 0.0
    assert psi([5.0] * 50, [9.0] * 20) == float("inf")


def test_ks_pvalue_small_when_shifted():
    rng = np.random.default_rng(2)
    stat, p = ks_test(rng.normal(0, 1, 500), rng.normal(1, 1, 500))
    assert stat > 0.3 and p < 0.001


def test_no_drift_no_action():
    ref, cur = make_df(220, 40, 500, 0), make_df(220, 40, 200, 1)
    r = analyze(ref, cur, CFG, CLASSES, None)
    assert r["decision"]["action"] == "no_action"
    assert not r["decision"]["data_drift"]


def test_drift_triggers_retrain():
    ref, cur = make_df(220, 40, 500, 0), make_df(120, 60, 200, 1)
    r = analyze(ref, cur, CFG, CLASSES, None)
    assert r["decision"]["action"] == "retrain" and r["decision"]["data_drift"]


def test_f1_drop_alone_triggers_retrain():
    ref, cur = make_df(220, 40, 500, 0), make_df(220, 40, 90, 1)
    true = (CLASSES * 30)
    pred = [t if i % 2 == 0 else CLASSES[(CLASSES.index(t) + 1) % 3] for i, t in enumerate(true)]
    cur["true_label"], cur["label"] = true, pred
    r = analyze(ref, cur, CFG, CLASSES, reference_f1=1.0)
    d = r["decision"]
    assert d["action"] == "retrain" and d["performance_drop"] and not d["data_drift"]
    assert r["performance"]["f1_drop"] > 0.3


def test_small_f1_drop_not_enough():
    perf = {"f1_drop": 0.03}
    feats = [{"drift": False}]
    assert decide(feats, perf, 100, CFG)["action"] == "no_action"


def test_insufficient_data():
    ref, cur = make_df(220, 40, 500, 0), make_df(120, 60, 10, 1)
    assert analyze(ref, cur, CFG, CLASSES, None)["decision"]["action"] == "insufficient_data"


def test_performance_none_without_labels():
    assert performance(make_df(1, 1, 5), CLASSES, 0.9) is None


def test_select_model_version_numeric_max():
    df = pd.DataFrame({"model_version": ["9", "10", "10", "2"], "x": range(4)})
    assert set(select_model_version(df)["x"]) == {1, 2}
    assert set(select_model_version(df, "9")["x"]) == {0}


def test_logs_join_labels(tree, params, tmp_path):
    splits = run_split(params, root=tree)
    write_split(splits, tree / params["split"]["out_dir"])
    manifests = [tree / params["split"]["out_dir"] / "new_train.csv"]
    mapping = label_map(manifests, tree)
    first = splits["new_train"][0]
    sha = sha256_file(tree / first["path"])
    assert mapping[sha] == first["label"]

    log = tmp_path / "p.jsonl"
    log.write_text(
        json.dumps({"image_sha256": sha, "label": "rock", "model_version": "1"}) + "\n"
        + json.dumps({"image_sha256": "tidak-dikenal", "label": "paper", "model_version": "1"}) + "\n"
    )
    df = attach_labels(load_prediction_log(log), mapping)
    assert df["true_label"].iloc[0] == first["label"]
    assert pd.isna(df["true_label"].iloc[1])
    assert performance(df, CLASSES, 1.0)["n_labeled"] == 1


def test_build_reference(tree, params):
    splits = run_split(params, root=tree)
    write_split(splits, tree / params["split"]["out_dir"])
    ref = build_reference(params, root=tree)
    assert len(ref) == len(splits["v1_train"])
    assert {"brightness", "contrast", "saturation", "mean_r", "label"} <= set(ref.columns)


def test_missing_log_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_prediction_log(tmp_path / "tidak-ada.jsonl")
