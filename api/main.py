import io
import os
import json
import logging
from datetime import datetime, timezone
from contextlib import asynccontextmanager

import torch
import mlflow
import mlflow.pytorch
from PIL import Image
from torchvision import transforms
from fastapi import FastAPI, File, UploadFile, HTTPException

from api.schemas import HealthResponse, PredictionResponse

os.makedirs("reports", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("reports/predictions.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("rps-api")

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_URI = os.getenv("MODEL_URI", "models:/rps-classifier@champion")
CLASS_NAMES = ["paper", "rock", "scissors"]

ml_models = {}

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    try:
        logger.info(f"Memuat model dari {MODEL_URI} (Tracking URI: {MLFLOW_TRACKING_URI})...")
        model = mlflow.pytorch.load_model(MODEL_URI, map_location=torch.device("cpu"))
        model.eval()
        ml_models["champion"] = model
        logger.info("Model @champion berhasil dimuat.")
    except Exception as e:
        logger.error(f"Gagal memuat model @champion: {e}")
        ml_models["champion"] = None
    yield
    ml_models.clear()


app = FastAPI(
    title="Rock-Paper-Scissors MLOps API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="ok",
        model_uri=MODEL_URI,
        model_loaded=ml_models.get("champion") is not None,
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=422, detail="File harus berupa gambar (image/*).")

    model = ml_models.get("champion")
    if model is None:
        raise HTTPException(status_code=503, detail="Model @champion belum tersedia di registry.")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=422, detail="File gambar rusak atau tidak dapat dibaca.")

    tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).tolist()

    prob_dict = {CLASS_NAMES[i]: round(float(probs[i]), 4) for i in range(len(CLASS_NAMES))}
    pred_idx = int(torch.argmax(logits, dim=1).item())
    pred_class = CLASS_NAMES[pred_idx]
    confidence = prob_dict[pred_class]

    log_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "filename": file.filename,
        "predicted_class": pred_class,
        "confidence": confidence,
        "probabilities": prob_dict,
    }
    logger.info(f"PREDICTION: {json.dumps(log_payload)}")

    return PredictionResponse(
        filename=file.filename or "uploaded_image",
        predicted_class=pred_class,
        confidence=confidence,
        probabilities=prob_dict,
    )
