"""Fitur ringkas gambar untuk pemantauan drift (dipakai API dan laporan K6)."""
from __future__ import annotations

from PIL import Image, ImageStat


def image_features(img: Image.Image) -> dict:
    rgb = ImageStat.Stat(img)
    gray = ImageStat.Stat(img.convert("L"))
    sat = ImageStat.Stat(img.convert("HSV").getchannel("S"))
    return {
        "width": img.size[0],
        "height": img.size[1],
        "mean_r": round(rgb.mean[0], 3),
        "mean_g": round(rgb.mean[1], 3),
        "mean_b": round(rgb.mean[2], 3),
        "brightness": round(gray.mean[0], 3),
        "contrast": round(gray.stddev[0], 3),
        "saturation": round(sat.mean[0], 3),
    }
