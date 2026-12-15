from pydantic import BaseModel, Field
from typing import Dict


class HealthResponse(BaseModel):
    status: str = "ok"
    model_uri: str
    model_loaded: bool


class PredictionResponse(BaseModel):
    filename: str
    predicted_class: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: Dict[str, float]
