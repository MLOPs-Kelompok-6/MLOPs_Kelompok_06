import pytest

from src.data.split import group_of, run, split_new


def test_group_of():
    assert group_of("rock01-012.png", r"^(.+?)-\d+") == "rock01"
    assert group_of("aneh.png", r"^(.+?)-\d+") == "aneh"


def test_v1_no_group_leak(tree, params):
    splits = run(params, root=tree)
    train_groups = {r["group"] for r in splits["v1_train"]}
    val_groups = {r["group"] for r in splits["v1_val"]}
    assert train_groups and val_groups
    assert not train_groups & val_groups
    # semua kelas ada di val
    assert {r["label"] for r in splits["v1_val"]} == {"paper", "rock", "scissors"}


def test_deterministic(tree, params):
    assert run(params, root=tree) == run(params, root=tree)


def test_new_split_by_session(tree, params):
    splits = run(params, root=tree)

    def sessions(name):
        return {r["group"].split("_s")[1] for r in splits[name]}

    assert sessions("new_train") == {"1", "2"}
    assert sessions("new_val") == {"3"}
    assert sessions("new_test") == {"4", "5"}
    # 3 kelas x 4 orang x 5 sesi
    assert sum(len(splits[k]) for k in ("new_train", "new_val", "new_test")) == 60


def test_unassigned_session_raises(tree, params):
    params["split"]["new_test_sessions"] = [4]  # sesi 5 tidak terpakai
    with pytest.raises(ValueError):
        split_new(tree / params["data"]["new_dir"], tree, params)


def test_overlapping_sessions_raises(tree, params):
    params["split"]["new_val_sessions"] = [2]
    with pytest.raises(ValueError):
        split_new(tree / params["data"]["new_dir"], tree, params)


def test_v1_only_when_new_empty(tree, params):
    import shutil
    shutil.rmtree(tree / "data/new")
    (tree / "data/new").mkdir()
    params["data"]["require_new"] = False
    splits = run(params, root=tree)
    assert set(splits) == {"v1_train", "v1_val", "v1_test"}
