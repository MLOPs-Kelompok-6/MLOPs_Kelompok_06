"""Kontak sheet (kolase thumbnail) per kelas untuk memeriksa salah label dengan mata.

    python scripts/contact_sheet.py data/new reports/contact_sheets
Hasil: <keluaran>/paper.jpg, rock.jpg, scissors.jpg. Tiap thumbnail diberi keterangan p<orang>s<sesi>.
Jika ada gambar yang gestur-nya tidak sesuai nama kelas, catat namanya lalu pindahkan/ganti nama.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def make_sheet(class_dir: Path, out_path: Path, cols: int = 10, thumb: int = 110) -> int:
    files = sorted(f for f in class_dir.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        return 0
    rows = (len(files) + cols - 1) // cols
    label_h = 14
    sheet = Image.new("RGB", (cols * thumb, rows * (thumb + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, f in enumerate(files):
        img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        img = ImageOps.fit(img, (thumb, thumb))
        x, y = (i % cols) * thumb, (i // cols) * (thumb + label_h)
        sheet.paste(img, (x, y))
        m = re.search(r"_p(\d)_s(\d)_", f.name)
        draw.text((x + 3, y + thumb + 1), f"p{m.group(1)}s{m.group(2)}" if m else f.stem[:10], fill="black")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=88)
    return len(files)


def main() -> int:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    for class_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        n = make_sheet(class_dir, out / f"{class_dir.name}.jpg")
        print(f"{class_dir.name}: {n} foto -> {out / (class_dir.name + '.jpg')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
