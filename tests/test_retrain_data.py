import pytest

pytest.importorskip("torch")

from src.data.split import run as run_split
from src.data.split import write as write_split
from src.features.dataset import make_retrain_loaders


def test_retrain_loaders_composition(tree, params):
    params["data"]["require_new"] = True
    splits = run_split(params, root=tree)
    write_split(splits, tree / params["split"]["out_dir"])
    train, val, v1_test, new_test = make_retrain_loaders(params, root=tree, img_size=32)

    rep = params["retrain"]["new_repeat"]
    assert len(train.dataset) == len(splits["v1_train"]) + rep * len(splits["new_train"])
    n_v1_val, n_new_val = len(splits["v1_val"]), len(splits["new_val"])
    assert len(val.dataset) >= n_v1_val + n_new_val           # foto kelompok diulang di validasi
    assert len(v1_test.dataset) == len(splits["v1_test"])
    assert len(new_test.dataset) == len(splits["new_test"])
    x, y = next(iter(new_test))
    assert x.shape[1:] == (3, 32, 32) and y.dtype.is_floating_point is False
