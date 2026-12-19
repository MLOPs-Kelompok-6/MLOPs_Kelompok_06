import base64
import io

import pytest
from PIL import Image

from src.features.image_io import decode_base64_image
from src.monitoring.image_features import image_features


def _b64(img: Image.Image, fmt="PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def test_decode_converts_to_rgb():
    raw, img = decode_base64_image(_b64(Image.new("RGBA", (20, 20), (1, 2, 3, 255))))
    assert img.mode == "RGB" and img.size == (20, 20) and len(raw) > 0


def test_decode_rejects_garbage():
    for bad in ["!!!", base64.b64encode(b"xyz").decode(), ""]:
        with pytest.raises(ValueError):
            decode_base64_image(bad)


def test_decode_rejects_oversize():
    with pytest.raises(ValueError):
        decode_base64_image(_b64(Image.new("RGB", (50, 50))), max_bytes=10)


def test_image_features_bright_vs_dark():
    white = image_features(Image.new("RGB", (30, 20), (255, 255, 255)))
    black = image_features(Image.new("RGB", (30, 20), (0, 0, 0)))
    assert white["brightness"] > 250
    assert black["brightness"] < 5
    assert white["width"] == 30 and white["height"] == 20
