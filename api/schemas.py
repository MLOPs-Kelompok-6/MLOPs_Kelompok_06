from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from src.features.image_io import decode_base64_image


class PredictRequest(BaseModel):
    image_base64: str = Field(
        ..., min_length=8, description="Gambar (JPG/PNG) yang dikodekan base64"
    )

    @field_validator("image_base64")
    @classmethod
    def must_be_valid_image(cls, v: str) -> str:
        decode_base64_image(v)  # ValueError -> HTTP 422
        return v


class PredictResponse(BaseModel):
    request_id: str
    label: str
    confidence: float
    probabilities: dict[str, float]
    model_name: str
    model_version: str
    model_alias: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_name: str | None = None
    model_alias: str | None = None
    model_version: str | None = None
    run_id: str | None = None
    classes: list[str] = []
