"""Satu ronde permainan: foto -> tebakan model -> pilihan komputer -> hasil."""
from __future__ import annotations

import random

from ui.client import ApiClient
from ui.game import computer_move, decide


def process_photo(client: ApiClient, image_bytes: bytes, min_confidence: float,
                  rng: random.Random | None = None) -> dict:
    """Melempar ApiError bila API bermasalah. status: 'played' atau 'low_confidence'."""
    pred = client.predict(image_bytes)
    if pred["confidence"] < min_confidence:
        return {"status": "low_confidence", "prediction": pred}
    player, computer = pred["label"], computer_move(rng)
    return {"status": "played", "prediction": pred, "player": player,
            "computer": computer, "result": decide(player, computer)}
