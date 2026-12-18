"""Kirim satu gambar ke API: python scripts/predict_demo.py foto.jpg [http://localhost:8000]"""
import base64
import json
import sys
import urllib.request

path = sys.argv[1]
base = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8000"
with open(path, "rb") as f:
    payload = json.dumps({"image_base64": base64.b64encode(f.read()).decode()}).encode()
req = urllib.request.Request(f"{base}/predict", payload, {"Content-Type": "application/json"})
with urllib.request.urlopen(req) as r:
    print(json.dumps(json.load(r), indent=2))
