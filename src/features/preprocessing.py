"""Preprocessing gambar. Dipakai bersama oleh training dan (nanti) API agar konsisten."""
from __future__ import annotations

from PIL import Image, ImageOps
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(img_size: int, augment: bool = False) -> transforms.Compose:
    ops: list = [transforms.Resize((img_size, img_size))]
    if augment:
        ops += [
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
            transforms.RandomRotation(15),
        ]
    ops += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(ops)


def load_rgb(path_or_file) -> Image.Image:
    """Buka gambar, perbaiki rotasi EXIF (foto HP), paksa mode RGB."""
    img = Image.open(path_or_file)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")
