"""Utilidades geométricas para tableros de damas N×N (8×8 y 10×10)."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def get_square_img(
    row: int,
    col: int,
    img: np.ndarray,
    size: int = 8,
    trim_ratio: float = 0.12,
) -> np.ndarray:
    h, w = img.shape[:2]
    y0, y1 = int(row * h / size), int((row + 1) * h / size)
    x0, x1 = int(col * w / size), int((col + 1) * w / size)
    square = img[y0:y1, x0:x1]
    ty = int((y1 - y0) * trim_ratio)
    tx = int((x1 - x0) * trim_ratio)
    if ty and tx and (y1 - y0) > 2 * ty and (x1 - x0) > 2 * tx:
        return square[ty:-ty, tx:-tx]
    return square


def board_to_screen_rc(row: int, col: int, size: int, white_at_bottom: bool) -> Tuple[int, int]:
    """Convierte (row, col) canónico del tablero a (screen_row, screen_col)."""
    if white_at_bottom:
        return row, col
    return size - 1 - row, size - 1 - col


def screen_to_board_rc(srow: int, scol: int, size: int, white_at_bottom: bool) -> Tuple[int, int]:
    """Convierte (screen_row, screen_col) en pantalla a (row, col) canónico."""
    if white_at_bottom:
        return srow, scol
    return size - 1 - srow, size - 1 - scol


def square_center_px(
    row: int,
    col: int,
    size: int,
    white_at_bottom: bool,
    region: Tuple[int, int, int, int],
) -> Tuple[int, int]:
    left, top, right, bottom = region
    sr, sc = board_to_screen_rc(row, col, size, white_at_bottom)
    x = left + (sc + 0.5) * (right - left) / size
    y = top + (sr + 0.5) * (bottom - top) / size
    return int(x), int(y)
