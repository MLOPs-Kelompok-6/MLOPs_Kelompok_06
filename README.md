# MLOps Kelompok 06 - Klasifikasi Gestur Tangan (Batu-Gunting-Kertas)

[![CI](https://github.com/MLOPs-Kelompok-6/MLOPs_Kelompok_06/actions/workflows/ci.yml/badge.svg)](https://github.com/MLOPs-Kelompok-6/MLOPs_Kelompok_06/actions)

> Draf awal. Baru K1 (data & versioning) dan K2-K3 (eksperimen, registry) untuk model v1.

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements-dev.txt
```

## Data (K1)
```bash
dvc repro            # validate -> split (foto kelompok boleh kosong saat v1)
```
Detail data: `data/README.md`.

## Eksperimen v1 (K2-K3)
```bash
python -m src.models.run_experiments --smoke   # uji cepat (tanpa unduh bobot, tanpa registry)
python -m src.models.run_experiments           # penuh: >= 10 run, model terbaik -> @champion
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Uji
```bash
pytest -q && ruff check .
```
