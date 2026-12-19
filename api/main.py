"""REST API klasifikasi gestur tangan: GET /health, POST /predict, POST /reload."""
from __future__ import annotations

import hashlib
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException

from api.model_service import MLflowModelService
from api.prediction_log import PredictionLogger
from api.schemas import HealthResponse, PredictRequest, PredictResponse
from src.features.image_io import decode_base64_image
from src.monitoring.image_features import image_features

logger = logging.getLogger("api")


def create_app(service=None, prediction_log: str | None = None) -> FastAPI:
    svc = service or MLflowModelService(
        os.getenv("MODEL_NAME", "rps-classifier"), os.getenv("MODEL_ALIAS", "champion")
    )
    log_path = prediction_log if prediction_log is not None else os.getenv(
        "PREDICTION_LOG", "logs/predictions.jsonl"
    )
    pred_logger = PredictionLogger(log_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            svc.load()
            logger.info("Model dimuat: %s", svc.info())
        except Exception as exc:  # noqa: BLE001 - API tetap hidup, /health melapor 503
            logger.warning("Model belum bisa dimuat: %s", exc)
        yield

    app = FastAPI(title="RPS Gesture Classifier", version="1.0", lifespan=lifespan)

    def require_model():
        if not svc.loaded:
            raise HTTPException(
                status_code=503,
                detail="Model belum dimuat. Pastikan alias model ada di registry, lalu POST /reload.",
            )

    @app.get("/health", response_model=HealthResponse)
    def health():
        require_model()
        return HealthResponse(status="ok", **svc.info())

    @app.post("/reload", response_model=HealthResponse)
    def reload_model():
        """Muat ulang model yang ditunjuk alias (mis. setelah v2 dipromosikan jadi champion)."""
        try:
            svc.load()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Gagal memuat model: {exc}") from exc
        return HealthResponse(status="ok", **svc.info())

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest):
        require_model()
        raw, img = decode_base64_image(req.image_base64)
        start = time.perf_counter()
        out = svc.predict(img)
        latency_ms = (time.perf_counter() - start) * 1000
        info = svc.info()
        request_id = uuid.uuid4().hex
        pred_logger.write({
            "request_id": request_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_name": info["model_name"], "model_version": info["model_version"],
            "label": out["label"], "confidence": out["confidence"],
            "probabilities": out["probabilities"], "latency_ms": round(latency_ms, 2),
            "image_sha256": hashlib.sha256(raw).hexdigest(),
            **image_features(img),
        })
        return PredictResponse(
            request_id=request_id, latency_ms=round(latency_ms, 2),
            model_name=info["model_name"], model_version=info["model_version"],
            model_alias=info["model_alias"], **out,
        )

    return app


app = create_app()
