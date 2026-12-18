"""Baca dan dekode gambar (hanya Pillow, tanpa torch) agar mudah dipakai API dan monitoring."""
from __future__ import annotations

import base64
import binascii
import io

from PIL import Image, ImageOps

MAX_IMAGE_BYTES = 8 * 1024 * 1024


def load_rgb(path_or_file) -> Image.Image:
    """Buka gambar, perbaiki rotasi EXIF (foto HP), paksa mode RGB."""
    img = Image.open(path_or_file)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def decode_base64_image(b64: str, max_bytes: int = MAX_IMAGE_BYTES) -> tuple[bytes, Image.Image]:
    """Dekode base64 -> (bytes asli, gambar RGB). Melempar ValueError jika tidak valid."""
    if b64.startswith("data:") and "," in b64:  # dukung format data URL
        b64 = b64.split(",", 1)[1]
    b64 = "".join(b64.split())
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("image_base64 bukan base64 yang valid") from exc
    if not raw:
        raise ValueError("gambar kosong")
    if len(raw) > max_bytes:
        raise ValueError(f"gambar lebih besar dari {max_bytes // (1024 * 1024)} MB")
    try:
        Image.open(io.BytesIO(raw)).verify()
        img = load_rgb(io.BytesIO(raw))
    except Exception as exc:
        raise ValueError("data bukan gambar yang valid") from exc
    return raw, img
