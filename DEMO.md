# Skenario Live Demo (6 langkah)

Prasyarat: `docker compose up -d`, `MLFLOW_TRACKING_URI=http://localhost:5000` pada terminal host,
foto kelompok sudah di `data/new` dan `dvc repro` sudah dijalankan, champion v1 sudah ada.

1. **MLflow UI** (http://localhost:5000): tunjukkan 11 run eksperimen, perbandingan metrik,
   dan model `rps-classifier` dengan alias `champion` di tab Models.
2. **Prediksi**: buka UI Streamlit (http://localhost:8501), ambil foto gestur lalu tunjukkan tebakan model,
   pilihan komputer, dan pemenangnya; versi model aktif tampil di sidebar (v1).
   Cadangan lewat terminal: `python scripts/predict_demo.py <foto>.jpg`.
3. **Batch baru + drift**:
   `python scripts/send_batch.py data/splits/new_train.csv data/splits/new_val.csv data/splits/new_test.csv`
   lalu `python -m src.monitoring.run_monitoring` (buka `reports/monitoring/evidently_drift.html`).
4. **Retraining**: `python -m src.models.retrain train` -> v2 tercatat sebagai `challenger`;
   tampilkan `reports/v1_vs_v2.md`.
5. **Promosi**: `python -m src.models.retrain promote`, lalu
   `curl -X POST localhost:8000/reload` lalu `curl localhost:8000/health` (versi 2);
   atau klik **Muat ulang model** di UI: sidebar berubah menjadi v2.
6. **CI**: tunjukkan GitHub Actions hijau pada commit terakhir.

Rekaman cadangan: siapkan video langkah 1-6 bila demo langsung gagal.
