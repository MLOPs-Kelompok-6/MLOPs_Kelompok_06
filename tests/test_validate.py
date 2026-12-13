import shutil

from src.data.validate import check_image, run
from tests.conftest import make_image


def test_dataset_valid(tree, params):
    result = run(params, root=tree)
    assert result["ok"], result
    assert result["sets"]["new"]["per_class"] == {"paper": 20, "rock": 20, "scissors": 20}


def test_corrupt_file_detected(tree, params):
    bad = tree / "data/new/rock/rock_p1_s1_01.jpg"
    bad.write_bytes(b"bukan gambar")
    result = run(params, root=tree)
    assert not result["ok"]
    assert any("corrupt" in e for e in result["sets"]["new"]["errors"])


def test_small_image_and_mode(tmp_path):
    make_image(tmp_path / "a.png", 1, size=(8, 8))
    errors, _ = check_image(tmp_path / "a.png", 16, ["RGB"])
    assert any("lebih kecil" in e for e in errors)
    make_image(tmp_path / "b.png", 2, size=(32, 32), mode="L")
    errors, _ = check_image(tmp_path / "b.png", 16, ["RGB", "RGBA"])
    assert any("mode L" in e for e in errors)


def test_unknown_class_folder(tree, params):
    (tree / "data/new/spock").mkdir()
    result = run(params, root=tree)
    assert any("tidak dikenal" in e for e in result["sets"]["new"]["errors"])


def test_filename_class_mismatch(tree, params):
    src = tree / "data/new/rock/rock_p1_s1_01.jpg"
    shutil.move(src, tree / "data/new/rock/paper_p1_s1_99.jpg")
    result = run(params, root=tree)
    assert any("!= folder" in e for e in result["sets"]["new"]["errors"])


def test_bad_filename(tree, params):
    shutil.move(tree / "data/new/rock/rock_p1_s1_01.jpg", tree / "data/new/rock/IMG_001.jpg")
    result = run(params, root=tree)
    assert any("tidak sesuai pola" in e for e in result["sets"]["new"]["errors"])


def test_cross_set_duplicate_is_error(tree, params):
    shutil.copy(
        tree / "data/raw/valid/rock/testrock01-00_png.rf.test.jpg",
        tree / "data/raw/train/rock/rock01-999_png.rf.test.jpg",
    )
    result = run(params, root=tree)
    assert not result["ok"]
    assert result["duplicates"]["errors"]


def test_empty_new_allowed_when_not_required(tree, params):
    shutil.rmtree(tree / "data/new")
    (tree / "data/new").mkdir()
    params["data"]["require_new"] = False
    result = run(params, root=tree)
    assert result["ok"], result
    assert result["sets"]["new"]["warnings"]


def test_empty_new_fails_when_required(tree, params):
    shutil.rmtree(tree / "data/new")
    (tree / "data/new").mkdir()
    params["data"]["require_new"] = True
    assert not run(params, root=tree)["ok"]
