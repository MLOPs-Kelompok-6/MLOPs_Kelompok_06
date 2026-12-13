import random
from pathlib import Path

import pytest
from PIL import Image

from src.data.common import ROOT, load_params

CLASSES = ["paper", "rock", "scissors"]


def make_image(path: Path, seed: int, size=(32, 32), mode="RGB", fmt=None):
    """Gambar noise acak; seed berbeda -> isi berbeda (hash unik)."""
    rng = random.Random(seed)
    channels = len(mode)
    data = bytes(rng.randrange(256) for _ in range(size[0] * size[1] * channels))
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.frombytes(mode, size, data).save(path, format=fmt)


@pytest.fixture
def params():
    p = load_params(ROOT / "params.yaml")
    p["validate"]["min_side"] = 16  # gambar uji kecil agar cepat
    return p


@pytest.fixture
def tree(tmp_path):
    """Dataset tiruan: 4 tangan x 3 gambar per kelas (train), 3 gambar uji, 4 orang x 5 sesi."""
    n = 0
    for cls in CLASSES:
        for hand in range(1, 5):
            for i in range(3):
                n += 1
                make_image(tmp_path / f"data/raw/train/{cls}/{cls}{hand:02d}-{i:03d}_png.rf.test.jpg", n, mode="RGB", fmt="JPEG")
        for i in range(3):
            n += 1
            make_image(tmp_path / f"data/raw/valid/{cls}/test{cls}01-{i:02d}_png.rf.test.jpg", n, mode="RGB", fmt="JPEG")
        for person in range(1, 5):
            for sess in range(1, 6):
                n += 1
                make_image(tmp_path / f"data/new/{cls}/{cls}_p{person}_s{sess}_01.jpg", n, fmt="JPEG")
    return tmp_path
