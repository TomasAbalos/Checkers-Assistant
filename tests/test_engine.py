import pytest

from checkersbot.engine.ai import CheckersAI
from checkersbot.rules import BLACK_MAN, WHITE, WHITE_KING, WHITE_MAN, CheckersBoard


def test_ai_finds_winning_double_jump():
    b = CheckersBoard("american", empty=True, turn=WHITE)
    b.set(5, 0, WHITE_MAN)
    b.set(4, 1, BLACK_MAN)
    b.set(2, 3, BLACK_MAN)
    # Otra ficha blanca que solo tiene jugada tranquila (pero la captura es obligatoria)
    b.set(5, 6, WHITE_MAN)

    ai = CheckersAI(difficulty=4)
    res = ai.best_move(b, depth=4)
    assert res.move is not None
    assert res.move.path == ((5, 0), (3, 2), (1, 4))


def test_ai_avoids_blundering_into_capture():
    b = CheckersBoard("american", empty=True, turn=WHITE)
    b.set(4, 3, WHITE_MAN)
    b.set(2, 1, BLACK_MAN)
    # Mover (4,3)->(3,2) regala la ficha a (2,1)x(4,3). Mover (4,3)->(3,4) es seguro.
    ai = CheckersAI(difficulty=4)
    res = ai.best_move(b, depth=4)
    assert res.move is not None
    assert res.move.end == (3, 4)


@pytest.mark.parametrize("variant", ["american", "spanish", "brazilian", "international"])
def test_ai_runs_cleanly_all_variants(variant):
    b = CheckersBoard(variant)
    ai = CheckersAI(difficulty=3, seed=42)
    res = ai.best_move(b, move_time=0.15)
    assert res.move is not None
    assert res.move in b.legal_moves()
    assert res.depth >= 1
    assert res.nodes >= 1
