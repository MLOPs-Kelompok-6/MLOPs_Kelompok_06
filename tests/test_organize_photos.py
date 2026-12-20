import importlib.util
import re
from pathlib import Path

import pytest
from PIL import Image

from src.data.common import ROOT, load_params

spec = importlib.util.spec_from_file_location("organize_photos", ROOT / "scripts/organize_photos.py")
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)


def make(path: Path, size=(40, 40), seed=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, (seed * 7 % 256, seed * 13 % 256, seed * 29 % 256))
    img.putpixel((seed % size[0], seed % size[1]), (255, 255, 255))
    img.save(path)


@pytest.fixture
def raw(tmp_path):
    n = 0
    for p in (1, 2):
        for s in (1, 2):
            for c in op.CLASSES:
                for i in range(5):
                    n += 1
                    make(tmp_path / f"raw/p{p}/s{s}/{c}/IMG_{i + 1:03d}.jpg", seed=n)
    return tmp_path / "raw"


def test_names_match_validation_pattern(raw, tmp_path):
    pattern = re.compile(load_params()["validate"]["new_filename_pattern"])
    r = op.organize(raw, tmp_path / "out")
    assert not r["errors"] and r["n_files"] == 60
    names = [f.name for f in (tmp_path / "out").rglob("*.jpg")]
    assert len(names) == 60 and all(pattern.match(n) for n in names)
    assert (tmp_path / "out/rock/rock_p2_s1_03.jpg").exists()


def test_dry_run_writes_nothing(raw, tmp_path):
    r = op.organize(raw, tmp_path / "out", dry_run=True)
    assert r["n_files"] == 60 and not (tmp_path / "out").exists()


def test_center_crop_and_resize(tmp_path):
    make(tmp_path / "raw/p1/s1/rock/a.jpg", size=(200, 100))
    op.organize(tmp_path / "raw", tmp_path / "out", per_session=1, max_size=64)
    img = Image.open(tmp_path / "out/rock/rock_p1_s1_01.jpg")
    assert img.size == (64, 64)


def test_invalid_folders_reported(raw, tmp_path):
    make(raw / "p9/s1/rock/a.jpg", seed=500)      # orang tidak valid
    make(raw / "p1/s7/rock/a.jpg", seed=501)      # sesi tidak valid
    make(raw / "p1/s1/spock/a.jpg", seed=502)     # kelas tidak dikenal
    r = op.organize(raw, tmp_path / "out", dry_run=True)
    assert len(r["errors"]) == 3


def test_count_warning_and_duplicates(tmp_path):
    for name in ("a.jpg", "b.jpg"):               # isi sama -> duplikat
        make(tmp_path / f"raw/p1/s1/rock/{name}", seed=3)
    r = op.organize(tmp_path / "raw", tmp_path / "out", per_session=5)
    assert any("diharapkan 5" in w for w in r["warnings"])
    assert any("duplikat" in w for w in r["warnings"])


def test_refuses_overwrite(raw, tmp_path):
    op.organize(raw, tmp_path / "out")
    r = op.organize(raw, tmp_path / "out")
    assert r["errors"]
    assert not op.organize(raw, tmp_path / "out", overwrite=True)["errors"]
