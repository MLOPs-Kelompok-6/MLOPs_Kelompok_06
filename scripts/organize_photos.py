"""Rapikan foto mentah anggota menjadi data/new/<kelas>/<kelas>_p<orang>_s<sesi>_<nn>.jpg

Struktur masukan (satu folder 'raw_photos' di luar Git):
    raw_photos/p1/s1/rock/IMG_001.jpg ...
                      /paper/...   /scissors/...
    raw_photos/p1/s2/...   raw_photos/p2/s1/...   dst.
    p = pemilik tangan (1-4), s = sesi (1-5), nama folder kelas = label.

Pemakaian:
    python scripts/organize_photos.py raw_photos --dry-run     # cek dulu, tidak menulis apa pun
    python scripts/organize_photos.py raw_photos               # tulis ke data/new
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

from PIL import Image, ImageOps

CLASSES = ["paper", "rock", "scissors"]
INPUT_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}

try:  # opsional: foto HEIC dari iPhone (pip install pillow-heif)
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass


def natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def prepare(path: Path, square: bool, max_size: int) -> tuple[Image.Image, bool]:
    """Buka, tegakkan (EXIF), RGB, crop persegi tengah bila perlu, kecilkan bila terlalu besar."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    cropped = False
    w, h = img.size
    if square and w != h:
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        img = img.crop((left, top, left + side, top + side))
        cropped = True
    if max(img.size) > max_size:
        img = img.resize((max_size, max_size) if square else
                         (max_size, round(max_size * img.size[1] / img.size[0])), Image.LANCZOS)
    return img, cropped


def organize(src: Path, dst: Path, per_session: int = 5, square: bool = True, max_size: int = 1080,
             dry_run: bool = False, overwrite: bool = False) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    counts: dict[tuple[str, int], int] = {}  # (kelas, orang) -> jumlah
    seen_hashes: dict[str, str] = {}
    n_cropped = 0
    plan: list[tuple[Path, Path]] = []

    for p_dir in sorted(d for d in src.iterdir() if d.is_dir()):
        pm = re.fullmatch(r"p([1-4])", p_dir.name)
        if not pm:
            errors.append(f"folder orang tidak valid: {p_dir.name} (harus p1..p4)")
            continue
        person = int(pm.group(1))
        for s_dir in sorted(d for d in p_dir.iterdir() if d.is_dir()):
            sm = re.fullmatch(r"s([1-5])", s_dir.name)
            if not sm:
                errors.append(f"folder sesi tidak valid: {p_dir.name}/{s_dir.name} (harus s1..s5)")
                continue
            session = int(sm.group(1))
            for c_dir in sorted(d for d in s_dir.iterdir() if d.is_dir()):
                if c_dir.name not in CLASSES:
                    errors.append(f"kelas tidak dikenal: {c_dir.relative_to(src)} (pilihan: {CLASSES})")
                    continue
                files = sorted((f for f in c_dir.iterdir() if f.is_file()), key=natural_key)
                images = [f for f in files if f.suffix.lower() in INPUT_EXT]
                for f in files:
                    if f.suffix.lower() not in INPUT_EXT:
                        warnings.append(f"dilewati (bukan gambar): {f.relative_to(src)}")
                if len(images) != per_session:
                    warnings.append(f"{c_dir.relative_to(src)}: {len(images)} foto (diharapkan {per_session})")
                for i, f in enumerate(images, start=1):
                    target = dst / c_dir.name / f"{c_dir.name}_p{person}_s{session}_{i:02d}.jpg"
                    plan.append((f, target))
                    counts[(c_dir.name, person)] = counts.get((c_dir.name, person), 0) + 1

    for f, target in plan:
        if target.exists() and not overwrite:
            errors.append(f"sudah ada (pakai --overwrite): {target.name}")
            continue
        try:
            img, cropped = prepare(f, square, max_size)
        except Exception as exc:  # noqa: BLE001 - file rusak / HEIC tanpa pillow-heif
            errors.append(f"gagal dibaca: {f.relative_to(src)} ({type(exc).__name__})")
            continue
        n_cropped += cropped
        digest = hashlib.sha256(img.tobytes()).hexdigest()
        if digest in seen_hashes:
            warnings.append(f"duplikat: {f.relative_to(src)} sama dengan {seen_hashes[digest]}")
        seen_hashes[digest] = str(f.relative_to(src))
        if not dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            img.save(target, "JPEG", quality=92)

    return {"counts": counts, "n_files": len(plan), "n_cropped": n_cropped,
            "errors": errors, "warnings": warnings}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("--dst", type=Path, default=Path("data/new"))
    ap.add_argument("--per-session", type=int, default=5)
    ap.add_argument("--max-size", type=int, default=1080)
    ap.add_argument("--no-square", action="store_true", help="jangan crop jadi persegi")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if not a.src.is_dir():
        sys.exit(f"folder tidak ditemukan: {a.src}")

    r = organize(a.src, a.dst, a.per_session, not a.no_square, a.max_size, a.dry_run, a.overwrite)
    print(f"{'[DRY-RUN] ' if a.dry_run else ''}{r['n_files']} foto diproses, {r['n_cropped']} di-crop persegi")
    print(f"{'kelas':<10}" + "".join(f"  p{p}" for p in range(1, 5)) + "  total")
    for c in CLASSES:
        row = [r["counts"].get((c, p), 0) for p in range(1, 5)]
        print(f"{c:<10}" + "".join(f"{n:4d}" for n in row) + f"{sum(row):7d}")
    for w in r["warnings"]:
        print("WARNING:", w)
    for e in r["errors"]:
        print("ERROR:", e)
    return 1 if r["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
