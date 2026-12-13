# Data

| Set | Lokasi | Sumber | Lisensi |
|---|---|---|---|
| Publik v1 (train + test) | `data/raw/train`, `data/raw/valid` | Rock-Paper-Scissors dataset (Laurence Moroney, via [Roboflow Public Datasets](https://public.roboflow.ai/classification/rock-paper-scissors)), 2.892 gambar sintetis (2.520 train + 372 valid/uji) | CC BY 4.0 di halaman Roboflow (turunan dari sumber asli Laurence Moroney yang berlisensi CC BY 2.0) |
| Foto kelompok ("data bulan depan") | `data/new/{rock,paper,scissors}` | Foto asli anggota Kelompok 6 | Data milik sendiri |

Data tidak disimpan di Git, tetapi dilacak DVC (`data/raw.dvc`, `data/new.dvc`).
Nama file foto kelompok: `<kelas>_p<orang>_s<sesi>_<nomor>.jpg`, mis. `rock_p1_s1_01.jpg`.
Pembagian sesi: s1-s2 train v2, s3 validasi v2, s4-s5 uji.
