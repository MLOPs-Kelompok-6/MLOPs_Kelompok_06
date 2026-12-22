# MLOps Kelompok 06 - Klasifikasi Gestur Tangan (Batu-Gunting-Kertas)

[![CI](https://github.com/MLOPs-Kelompok-6/MLOPs_Kelompok_06/actions/workflows/ci.yml/badge.svg)](https://github.com/MLOPs-Kelompok-6/MLOPs_Kelompok_06/actions)

> Siklus MLOps end-to-end **K1–K7** lengkap: data & versioning (DVC), tracking eksperimen & registry (MLflow + Optuna), serving API + UI (FastAPI, Streamlit, Docker), CI/CD & testing (GitHub Actions, pytest, ruff), monitoring drift (PSI, KS-test, Evidently), serta retraining & promosi model `v2`.
>
> **Video Demo End-to-End (Google Drive):** https://drive.google.com/file/d/1Gi5qgd5QsxXTwWFfhbul8PVUvelQn0zm/view?usp=sharing

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements-dev.txt
```

## 1. Data & Remote DVC (K1)
Remote DVC disimpan pada folder bersama **Google Drive** (karena DagsHub sedang menutup pendaftaran akun baru).
> **Tautan folder Google Drive:** https://drive.google.com/drive/folders/1QhaUHgVzFtKFgtEi88uEOhI7gISc8cn-?usp=sharing
> *(Akses: dosen `Anyone with the link → Viewer`, anggota kelompok `Editor`.)*

Atur remote lokal di `.dvc/config.local` (otomatis tidak masuk Git karena path berbeda di tiap komputer):
```powershell
dvc remote add -d --local storage "<jalur-folder-bersama-di-komputer-anda>"
dvc remote list --local
```
> **Catatan jika tidak memakai Google Drive for Desktop (unduh sebagai ZIP via browser):**
> 1. Unduh folder Drive di atas sebagai ZIP; jika Google Drive memecah unduhan menjadi beberapa `.zip`, ekstrak **semua bagian** ke **folder tujuan yang sama** dan arahkan path `storage` ke folder yang di dalamnya langsung berisi subfolder `files/`.
> 2. Google Drive web otomatis menambahi ekstensi (`.jpg`/`.png`/`.zip`) pada berkas hash DVC saat membuat arsip ZIP. Sebelum menjalankan `dvc pull`, hapus ekstensi tambahan di dalam `files/md5` terlebih dahulu:
>    - **Windows (PowerShell):**
>      ```powershell
>      Get-ChildItem "<jalur-folder-ekstrak>\files\md5" -Recurse -File | Where-Object { $_.Extension -notin "", ".dir" } | Rename-Item -NewName { $_.BaseName }
>      ```
>    - **Linux/macOS (Bash):**
>      ```bash
>      find "<jalur-folder-ekstrak>/files/md5" -type f ! -name "*.dir" -name "*.*" -exec sh -c 'for f; do mv "$f" "${f%.*}"; done' _ {} +
>      ```

Pilih salah satu jalur `dvc pull`:
```bash
dvc pull mlflow-data.dvc     # cepat (~141 MB): cukup untuk menjalankan API + UI via docker compose
dvc pull                     # penuh (~900 MB): termasuk data/raw & data/new untuk ulang monitoring/retraining
```
Validasi dan split data:
```bash
dvc repro validate split drift_reference
```
*(Selalu sebut nama stage agar tidak mengulang training v1 dari awal. Jangan dua orang menjalankan `dvc push` bersamaan.)*
Detail data & lisensi: `data/README.md`.

## 2. MLflow server + eksperimen v1 (K2-K3)
MLflow dijalankan sebagai server Docker; datanya ada di `mlflow-data/` (dilacak DVC).
```bash
docker compose up -d mlflow
set MLFLOW_TRACKING_URI=http://localhost:5000        # PowerShell: $env:MLFLOW_TRACKING_URI="http://localhost:5000"
python -m src.models.run_experiments --smoke          # uji cepat
python -m src.models.run_experiments                  # penuh, model terbaik -> @champion
```
UI: http://localhost:5000. Setelah selesai: `dvc add mlflow-data && git add mlflow-data.dvc .gitignore && dvc push`.

## 3. API (K4)
```bash
docker compose up --build        # MLflow + API
curl http://localhost:8000/health
python scripts/predict_demo.py contoh.jpg
```
- `GET /health` status + versi model aktif; `POST /predict` body `{"image_base64": "..."}`;
  `POST /reload` memuat ulang model yang ditunjuk alias `champion`.
- Setiap prediksi dicatat di `logs/predictions.jsonl` (untuk monitoring K6).

## 4. UI game (Streamlit)
```bash
docker compose up --build          # MLflow + API + UI
# buka http://localhost:8501
streamlit run ui/app.py            # alternatif tanpa Docker (API_URL default http://localhost:8000)
```
Ambil foto lewat kamera atau unggah file: model menebak gesturnya, komputer memilih acak, lalu tampil
pemenangnya. Jika keyakinan model di bawah batas (default 60%), ronde tidak dimainkan dan pengguna
diminta foto ulang. Logika game ada di `ui/game.py`, panggilan ke API di `ui/client.py`.

## 5. Monitoring (K6)
```bash
dvc repro drift_reference                                  # fitur gambar data latih v1 (referensi)
python scripts/send_batch.py data/splits/new_train.csv data/splits/new_val.csv data/splits/new_test.csv
python -m src.monitoring.run_monitoring                    # drift (PSI, KS) + kinerja dari log API
```
Keluaran di `reports/monitoring/`: `drift_report.json`, `feature_distributions.png`, `evidently_drift.html`.
Aturan pemicu (`params.yaml` bagian `monitoring`): retraining jika >= 50% fitur PSI > 0,2
**atau** F1-macro turun > 5 poin dari acuan v1; data < 30 gambar -> "data belum cukup".

## 6. Retraining v2 dan promosi (K7)
```bash
python -m src.models.retrain train      # latih v2 dari bobot champion, daftarkan @challenger
python -m src.models.retrain promote    # promosikan HANYA jika lolos kriteria
curl -X POST http://localhost:8000/reload   # API memuat model baru; cek GET /health
```
Data v2: train = data v1 + foto kelompok sesi 1-2, validasi = sesi 3, uji = sesi 4-5 (tidak pernah dipakai melatih).
Kriteria promosi (`params.yaml` bagian `retrain`): F1-macro foto kelompok sesi 4-5 naik >= 5 poin
**dan** F1-macro uji v1 turun <= 1 poin. Hasil perbandingan: `reports/v1_vs_v2.md` dan `reports/v1_vs_v2.json`.
Champion lama otomatis diberi alias `previous` untuk rollback. Skenario demo lengkap: `DEMO.md`.

## Hasil Perbandingan v1 vs v2
| Metrik | v1 (`@previous`) | v2 (`@champion`) | Selisih |
|---|---:|---:|---:|
| F1-macro foto kelompok (`new_test`, sesi 4–5, n=120) | `0.2153` | **`0.7091`** | **+49.4 poin** |
| Akurasi foto kelompok (`new_test`, sesi 4–5, n=120) | `0.3083` | **`0.7000`** | **+39.2 poin** |
| F1-macro uji v1 (data publik, n=372) | `1.0000` | **`1.0000`** | **+0.0 poin** |
| F1-macro gabungan (info, n=492) | `0.8342` | **`0.9280`** | **+9.4 poin** |

- **Keputusan promosi:** **DIPROMOSIKAN** (naik ≥ 5 poin pada `new_test` dan turun ≤ 1 poin pada `v1_test`).
- Detail confusion matrix, temuan `scissors` 0/100 di v1, dan keterbatasan model: lihat [`MODEL_CARD.md`](MODEL_CARD.md) serta [`reports/v1_vs_v2.md`](reports/v1_vs_v2.md).

## Pembagian Tugas Anggota (Kelompok 6)
| No | Nama | NIM | Peran |
|---:|---|---|---|
| 1 | Muhammad Naufal Al-Ghani | 123450116 | Data & versioning (K1) |
| 2 | Akeyla Fairuz Shafi | 123450119 | Experiment tracking & registry (K2, K3) |
| 3 | Muhammad Ridwan | 123450091 | Serving API, Docker & UI Streamlit (K4) |
| 4 | Muhammad Naufal Ramadhan | 123450113 | CI/CD, testing & monitoring (K5, K6, K7) |

## Dokumentasi & Video Demo
- **Video demo (5–7 menit):** https://drive.google.com/file/d/1Gi5qgd5QsxXTwWFfhbul8PVUvelQn0zm/view?usp=sharing
- **Laporan teknis:** [`reports/Laporan_MLOps_Kelompok_06_RPS.pdf`](reports/Laporan_MLOps_Kelompok_06_RPS.pdf)
- **Slide presentasi:** [`reports/MLOps_Kel06_Presentasi.pptx`](reports/MLOps_Kel06_Presentasi.pptx)
- **Lembar kontribusi:** [`reports/MLOPS_Kel06_Kontribusi.pdf`](reports/MLOPS_Kel06_Kontribusi.pdf)

## Uji
```bash
pytest -q && ruff check .
```
