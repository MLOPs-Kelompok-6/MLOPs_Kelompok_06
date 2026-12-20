"""Logika game batu-gunting-kertas (murni Python, tanpa Streamlit) agar mudah diuji."""
from __future__ import annotations

import random

MOVES = ("rock", "paper", "scissors")
BEATS = {"rock": "scissors", "scissors": "paper", "paper": "rock"}  # kunci mengalahkan nilai
NAMES = {"rock": "Batu", "paper": "Kertas", "scissors": "Gunting"}
EMOJI = {"rock": "✊", "paper": "✋", "scissors": "✌️"}


def decide(player: str, computer: str) -> str:
    """Hasil dari sudut pandang pemain: 'win', 'lose', atau 'draw'."""
    if player not in MOVES or computer not in MOVES:
        raise ValueError(f"gerakan tidak valid: {player!r}, {computer!r}")
    if player == computer:
        return "draw"
    return "win" if BEATS[player] == computer else "lose"


def computer_move(rng: random.Random | None = None) -> str:
    """Pilihan komputer: acak dan tidak bergantung pada tebakan model (agar adil)."""
    return (rng or random.SystemRandom()).choice(MOVES)


def new_score() -> dict[str, int]:
    return {"win": 0, "lose": 0, "draw": 0}


def update_score(score: dict[str, int], result: str) -> dict[str, int]:
    out = dict(score)
    out[result] += 1
    return out


RESULT_TEXT = {"win": "Kamu menang! 🎉", "lose": "Komputer menang 😅", "draw": "Seri 🤝"}
