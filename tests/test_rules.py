import pytest

from checkersbot.rules import (
    BLACK,
    BLACK_KING,
    BLACK_MAN,
    EMPTY,
    WHITE,
    WHITE_KING,
    WHITE_MAN,
    CheckersBoard,
    VARIANTS,
)


@pytest.mark.parametrize("variant_id,expected_size,expected_per_side", [
    ("american", 8, 12),
    ("spanish", 8, 12),
    ("brazilian", 8, 12),
    ("international", 10, 20),
])
def test_initial_setup_all_variants(variant_id, expected_size, expected_per_side):
    b = CheckersBoard(variant_id)
    assert b.size == expected_size
    wm, wk, bm, bk = b.piece_counts()
    assert (wm, wk, bm, bk) == (expected_per_side, 0, expected_per_side, 0)
    moves = b.legal_moves()
    assert len(moves) > 0
    assert all(not m.is_capture for m in moves)


def test_american_mandatory_multi_jump_and_promotion_stops():
    b = CheckersBoard("american", empty=True, turn=WHITE)
    b.set(4, 1, WHITE_MAN)
    b.set(3, 2, BLACK_MAN)
    b.set(1, 4, BLACK_MAN)
    # Pieza rival extra en (1, 6) que NO debe capturarse porque coronar en (0,5) detiene el turno
    b.set(1, 6, BLACK_MAN)

    moves = b.legal_moves()
    assert len(moves) == 1
    m = moves[0]
    assert m.path == ((4, 1), (2, 3), (0, 5))
    assert m.captured == ((3, 2), (1, 4))
    assert m.promotes is True

    b.push(m)
    assert b.get(0, 5) == WHITE_KING
    assert b.get(3, 2) == EMPTY and b.get(1, 4) == EMPTY
    assert b.get(1, 6) == BLACK_MAN

    b.pop()
    assert b.get(4, 1) == WHITE_MAN
    assert b.get(3, 2) == BLACK_MAN
    assert b.get(1, 4) == BLACK_MAN
    assert b.get(0, 5) == EMPTY


def test_spanish_flying_king_and_quality_rule():
    # Damas Españolas: dark_parity = 0 -> (r+c)%2 == 0
    b = CheckersBoard("spanish", empty=True, turn=WHITE)
    b.set(4, 4, WHITE_KING)
    # Dos capturas de 1 ficha: una captura peón en (3,3), la otra captura DAMA en (2,6)
    b.set(3, 3, BLACK_MAN)
    b.set(2, 6, BLACK_KING)

    moves = b.legal_moves()
    assert len(moves) > 0
    # Regla de calidad: debe capturar obligatoriamente la DAMA en (2, 6)
    assert all(m.captured == ((2, 6),) for m in moves)
    assert any(m.end == (1, 7) for m in moves)


def test_brazilian_majority_and_backwards_capture_no_mid_promotion():
    b = CheckersBoard("brazilian", empty=True, turn=WHITE)
    b.set(2, 1, WHITE_MAN)
    b.set(1, 2, BLACK_MAN)
    b.set(1, 4, BLACK_MAN)  # tras aterrizar en (0,3), en brasileñas sigue comiendo hacia atrás a (2,5)!

    moves = b.legal_moves()
    assert len(moves) == 1
    m = moves[0]
    assert m.path == ((2, 1), (0, 3), (2, 5))
    assert m.captured == ((1, 2), (1, 4))
    # Como NO terminó en la fila 0, no corona según reglas brasileñas/FMJD
    assert m.promotes is False


def test_international_10x10_majority_capture():
    b = CheckersBoard("international", empty=True, turn=WHITE)
    b.set(7, 2, WHITE_MAN)
    b.set(6, 3, BLACK_MAN)
    b.set(4, 5, BLACK_MAN)
    # Otra ficha blanca que solo captura 1 (aislada de la cadena de 2)
    b.set(9, 8, WHITE_MAN)
    b.set(8, 7, BLACK_MAN)

    moves = b.legal_moves()
    assert len(moves) == 1
    assert len(moves[0].captured) == 2
    assert moves[0].start == (7, 2)
    assert moves[0].end == (3, 6)
