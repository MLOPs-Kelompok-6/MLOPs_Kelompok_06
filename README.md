# MLOps Kelompok 06 - Klasifikasi Gestur Tangan (Batu-Gunting-Kertas)

[![CI](https://github.com/MLOPs-Kelompok-6/MLOPs_Kelompok_06/actions/workflows/ci.yml/badge.svg)](https://github.com/MLOPs-Kelompok-6/MLOPs_Kelompok_06/actions)

> Draf awal. Sudah ada: K1 (data), K2-K3 (eksperimen, registry), K4 (API + Docker), K6 (monitoring). Menyusul: K7.

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements-dev.txt
```

## 1. Data (K1)
```bash
dvc pull             # setelah remote DVC diatur
dvc repro validate split
```
Detail data: `data/README.md`.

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

## 4. Monitoring (K6)
```bash
dvc repro drift_reference                                  # fitur gambar data latih v1 (referensi)
python scripts/send_batch.py data/splits/new_train.csv data/splits/new_val.csv data/splits/new_test.csv
python -m src.monitoring.run_monitoring                    # drift (PSI, KS) + kinerja dari log API
```
Keluaran di `reports/monitoring/`: `drift_report.json`, `feature_distributions.png`, `evidently_drift.html`.
Aturan pemicu (`params.yaml` bagian `monitoring`): retraining jika >= 50% fitur PSI > 0,2
**atau** F1-macro turun > 5 poin dari acuan v1; data < 30 gambar -> "data belum cukup".

## Uji
```bash
pytest -q && ruff check .
```
