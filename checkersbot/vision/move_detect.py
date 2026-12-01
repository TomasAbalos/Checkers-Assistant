"""Detección de cambios en el tablero y reconocimiento de jugadas (simples y saltos múltiples)."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import cv2
import numpy as np

from ..rules import EMPTY, CheckersBoard, Move, piece_color
from .squares import get_square_img

CHANGE_MEAN = 9.0


def board_changed(old_gray: np.ndarray, new_gray: np.ndarray, size: int) -> bool:
    """True si alguna casilla cambió visualmente respecto al cuadro anterior."""
    for r in range(size):
        for c in range(size):
            if (
                cv2.absdiff(
                    get_square_img(r, c, old_gray, size=size),
                    get_square_img(r, c, new_gray, size=size),
                ).mean()
                > CHANGE_MEAN
            ):
                return True
    return False


def _color_grid(grid: Sequence[Sequence[str]]) -> List[List[int]]:
    """Convierte un grid de etiquetas a ocupación por color (1=w, -1=b, 0=vacío)."""
    out = []
    for row in grid:
        out.append([1 if lbl.startswith("w") else (-1 if lbl.startswith("b") else 0) for lbl in row])
    return out


def match_move_from_grid(
    board: CheckersBoard,
    observed_grid: Sequence[Sequence[str]],
    white_at_bottom: bool,
) -> List[Move]:
    """Devuelve todas las jugadas legales cuyo tablero resultante coincide con observed_grid.

    Compara primero por coincidencia exacta de etiquetas y, si un rey recién coronado
    todavía se clasifica visualmente como peón (o viceversa), hace fallback por
    coincidencia exacta de colores/ocupación (que en damas es inequívoco).
    """
    legal = board.legal_moves()
    if not legal:
        return []

    exact: List[Move] = []
    color_matches: List[Move] = []
    obs_colors = _color_grid(observed_grid)

    for m in legal:
        board.push(m)
        pred_grid = board.to_grid(white_at_bottom)
        board.pop()

        if pred_grid == observed_grid:
            exact.append(m)
        elif _color_grid(pred_grid) == obs_colors:
            color_matches.append(m)

    if len(exact) == 1:
        return exact
    if exact:
        return exact
    return color_matches


def match_two_ply_from_grid(
    board: CheckersBoard,
    observed_grid: Sequence[Sequence[str]],
    white_at_bottom: bool,
) -> List[Tuple[Move, Move]]:
    """Intenta explicar observed_grid mediante 2 jugadas legales consecutivas (nuestra + rival)."""
    obs_colors = _color_grid(observed_grid)
    found: List[Tuple[Move, Move]] = []
    for m1 in board.legal_moves():
        board.push(m1)
        for m2 in board.legal_moves():
            board.push(m2)
            pred = board.to_grid(white_at_bottom)
            board.pop()
            if _color_grid(pred) == obs_colors:
                found.append((m1, m2))
                if len(found) > 2:
                    board.pop()
                    return found
        board.pop()
    return found
