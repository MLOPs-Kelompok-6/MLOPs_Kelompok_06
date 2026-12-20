import random
from collections import Counter

import pytest

from ui.game import MOVES, computer_move, decide, new_score, update_score


@pytest.mark.parametrize("player,computer,expected", [
    ("rock", "scissors", "win"), ("scissors", "paper", "win"), ("paper", "rock", "win"),
    ("scissors", "rock", "lose"), ("paper", "scissors", "lose"), ("rock", "paper", "lose"),
    ("rock", "rock", "draw"), ("paper", "paper", "draw"), ("scissors", "scissors", "draw"),
])
def test_decide_all_nine_combinations(player, computer, expected):
    assert decide(player, computer) == expected


def test_decide_rejects_unknown_move():
    with pytest.raises(ValueError):
        decide("spock", "rock")
    with pytest.raises(ValueError):
        decide("rock", "lizard")


def test_computer_move_is_valid_and_roughly_uniform():
    rng = random.Random(0)
    counts = Counter(computer_move(rng) for _ in range(3000))
    assert set(counts) == set(MOVES)
    assert all(850 < n < 1150 for n in counts.values())


def test_computer_move_deterministic_with_seed():
    a = [computer_move(random.Random(5)) for _ in range(5)]
    b = [computer_move(random.Random(5)) for _ in range(5)]
    assert a == b


def test_default_rng_returns_valid_move():
    assert computer_move() in MOVES


def test_score_update_is_pure():
    s = new_score()
    s2 = update_score(update_score(s, "win"), "draw")
    assert s == {"win": 0, "lose": 0, "draw": 0}
    assert s2 == {"win": 1, "lose": 0, "draw": 1}
