"""Klien HTTP untuk API klasifikasi (GET /health, POST /predict, POST /reload)."""
from __future__ import annotations

import base64


class ApiError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class ApiClient:
    def __init__(self, base_url: str, session=None, timeout: float = 15):
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        if session is None:
            import requests

            session = requests.Session()
            session.trust_env = False  # abaikan proxy dari lingkungan: API ada di localhost/jaringan Docker
        self.session = session

    def _call(self, method: str, path: str, **kwargs) -> dict:
        try:
            resp = getattr(self.session, method)(f"{self.base}{path}", timeout=self.timeout, **kwargs)
        except Exception as exc:
            raise ApiError(f"API tidak dapat dihubungi di {self.base} ({type(exc).__name__})") from exc
        if resp.status_code == 200:
            return resp.json()
        try:
            detail = resp.json().get("detail")
        except Exception:  # noqa: BLE001
            detail = None
        if resp.status_code == 422:
            raise ApiError("Gambar tidak valid atau tidak terbaca oleh API.", 422)
        if resp.status_code == 503:
            raise ApiError(f"Model belum siap di server: {detail or 'alias champion belum ada'}", 503)
        raise ApiError(f"API mengembalikan HTTP {resp.status_code}: {detail}", resp.status_code)

    def health(self) -> dict:
        return self._call("get", "/health")

    def reload(self) -> dict:
        return self._call("post", "/reload")

    def predict(self, image_bytes: bytes) -> dict:
        payload = {"image_base64": base64.b64encode(image_bytes).decode()}
        return self._call("post", "/predict", json=payload)
