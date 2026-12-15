import asyncio
import io
import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import mlflow
import mlflow.pytorch
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from mlflow.exceptions import MlflowException
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from api.schemas import HealthResponse, PredictionResponse

os.makedirs("reports", exist_ok=True)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rps-api")

MODEL_URI = os.getenv("MODEL_URI", "models:/rps-classifier@champion")
CLASSES = ["paper", "rock", "scissors"]
LOG_PATH = Path("reports/predictions.log")
ml_models = {}

preprocess = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _append_prediction_log(log_entry: dict) -> None:
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry) + "\n")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        logger.info(f"Memuat model dari {MODEL_URI}...")
        model = mlflow.pytorch.load_model(MODEL_URI, map_location="cpu")
        model.eval()
        ml_models["champion"] = model
        logger.info("Model @champion berhasil dimuat.")
    except (MlflowException, OSError, RuntimeError) as e:
        logger.error(f"Gagal memuat model @champion: {e}")
        ml_models["champion"] = None
    yield
    ml_models.clear()


app = FastAPI(title="RPS Classifier API", version="1.0.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        model_uri=MODEL_URI,
        model_loaded=ml_models.get("champion") is not None,
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: Annotated[UploadFile, File()]):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=422, detail="File harus berupa gambar (image/*).")

    model = ml_models.get("champion")
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model @champion belum tersedia atau gagal dimuat dari MLflow Registry.",
        )

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=422, detail="File gambar rusak atau tidak dapat dibaca."
        ) from exc

    input_tensor = preprocess(image).unsqueeze(0)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).tolist()

    prob_dict = {cls_name: round(float(p), 4) for cls_name, p in zip(CLASSES, probs)}
    pred_idx = int(torch.argmax(torch.tensor(probs)).item())
    predicted_class = CLASSES[pred_idx]
    confidence = round(float(probs[pred_idx]), 4)

    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "filename": file.filename,
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": prob_dict,
    }
    await asyncio.to_thread(_append_prediction_log, log_entry)

    return PredictionResponse(
        predicted_class=predicted_class,
        confidence=confidence,
        probabilities=prob_dict,
    )
