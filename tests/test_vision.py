import cv2
import numpy as np
import pytest

from checkersbot.rules import (
    BLACK_KING,
    BLACK_MAN,
    EMPTY,
    WHITE,
    WHITE_KING,
    WHITE_MAN,
    CheckersBoard,
)
from checkersbot.vision.board_detect import locate_board
from checkersbot.vision.move_detect import match_move_from_grid
from checkersbot.vision.recognizer import CheckersRecognizer


def render_synthetic_board(
    board: CheckersBoard,
    *,
    sq_px: int = 56,
    white_at_bottom: bool = True,
    light_sq=(235, 224, 200),
    dark_sq=(105, 138, 86),
    white_piece=(242, 240, 232),
    black_piece=(40, 44, 52),
    margin: int = 40,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Renderiza una imagen BGR sintética con tablero N×N centrado sobre un escritorio oscuro."""
    n = board.size
    side = n * sq_px
    canvas = np.full((side + 2 * margin, side + 2 * margin, 3), (24, 28, 36), dtype=np.uint8)
    grid = board.to_grid(white_at_bottom)

    for r in range(n):
        for c in range(n):
            x0, y0 = margin + c * sq_px, margin + r * sq_px
            is_dark = (r + c) % 2 == board.dark_parity
            col = dark_sq if is_dark else light_sq
            cv2.rectangle(canvas, (x0, y0), (x0 + sq_px - 1, y0 + sq_px - 1), col, -1)

            lbl = grid[r][c]
            if lbl == "empty":
                continue
            cx, cy = x0 + sq_px // 2, y0 + sq_px // 2
            rad = int(sq_px * 0.37)
            pcol = white_piece if lbl.startswith("w") else black_piece
            cv2.circle(canvas, (cx, cy), rad, pcol, -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), rad, (15, 15, 15), 2, cv2.LINE_AA)
            if lbl.endswith("K"):
                # Corona dorada en el centro
                cv2.circle(canvas, (cx, cy), int(rad * 0.42), (30, 205, 250), -1, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), int(rad * 0.42), (10, 70, 140), 2, cv2.LINE_AA)

    region = (margin, margin, margin + side, margin + side)
    return canvas, region


@pytest.mark.parametrize("variant", ["american", "international"])
def test_locate_board_8x8_and_10x10(variant):
    b = CheckersBoard(variant)
    img, expected = render_synthetic_board(b, sq_px=52)
    detected = locate_board(img, board_size=b.size)
    assert detected is not None
    for d, e in zip(detected, expected):
        assert abs(d - e) <= 6


@pytest.mark.parametrize("piece_colors", [
    ((242, 240, 232), (38, 42, 50)),   # blanco vs negro
    ((50, 60, 225), (30, 30, 35)),     # rojo (BGR) vs negro
])
def test_recognizer_classifies_men_and_kings(piece_colors):
    b = CheckersBoard("american", empty=True, turn=WHITE)
    b.set(5, 0, WHITE_MAN)
    b.set(5, 2, WHITE_MAN)
    b.set(5, 4, WHITE_MAN)
    b.set(3, 2, WHITE_KING)
    b.set(2, 1, BLACK_MAN)
    b.set(2, 3, BLACK_MAN)
    b.set(2, 5, BLACK_MAN)
    b.set(4, 5, BLACK_KING)

    img, (l, t, r, bt) = render_synthetic_board(
        b, white_piece=piece_colors[0], black_piece=piece_colors[1]
    )
    crop = img[t:bt, l:r]
    rec = CheckersRecognizer()
    grid, conf = rec.classify_squares(crop, size=8)
    assert grid == b.to_grid(white_at_bottom=True)
    assert float(conf.min()) >= 0.60


def test_move_detect_matches_double_jump():
    b = CheckersBoard("american", empty=True, turn=WHITE)
    b.set(5, 0, WHITE_MAN)
    b.set(4, 1, BLACK_MAN)
    b.set(2, 3, BLACK_MAN)
    b.set(2, 7, BLACK_MAN)

    after = b.copy()
    expected_move = b.legal_moves()[0]
    after.push(expected_move)

    img, (l, t, r, bt) = render_synthetic_board(after)
    rec = CheckersRecognizer()
    obs_grid, _ = rec.classify_squares(img[t:bt, l:r], size=8)

    matched = match_move_from_grid(b, obs_grid, white_at_bottom=True)
    assert matched == [expected_move]
