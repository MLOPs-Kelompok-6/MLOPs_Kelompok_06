"""Kirim banyak foto ke API (mensimulasikan trafik produksi).
Contoh: python scripts/send_batch.py data/splits/new_train.csv data/splits/new_val.csv data/splits/new_test.csv
"""
import base64
import csv
import json
import sys
import urllib.request

API = "http://localhost:8000"
ok = fail = 0
for manifest in sys.argv[1:]:
    with open(manifest, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            with open(row["path"], "rb") as img:
                body = json.dumps({"image_base64": base64.b64encode(img.read()).decode()}).encode()
            req = urllib.request.Request(f"{API}/predict", body, {"Content-Type": "application/json"})
            try:
                urllib.request.urlopen(req).read()
                ok += 1
            except Exception as exc:  # noqa: BLE001
                fail += 1
                print("gagal:", row["path"], exc)
print(f"terkirim: {ok}, gagal: {fail}")
