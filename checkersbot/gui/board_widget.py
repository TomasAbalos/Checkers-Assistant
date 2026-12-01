"""Tablero interactivo de Damas en PyQt6 para practicar offline contra la IA o 2 jugadores."""

from __future__ import annotations

from typing import List, Optional, Tuple

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QRadialGradient
from PyQt6.QtWidgets import QSizePolicy, QWidget

from ..rules import (
    BLACK_KING,
    BLACK_MAN,
    EMPTY,
    WHITE_KING,
    WHITE_MAN,
    CheckersBoard,
    Move,
    is_king,
    piece_color,
)
from ..vision.squares import board_to_screen_rc, screen_to_board_rc
from .overlay import draw_arrow_segment


class CheckersBoardWidget(QWidget):
    """Widget de tablero N×N interactivo (8×8 y 10×10) con pistas de IA y saltos múltiples."""

    move_played = pyqtSignal(object)  # emite Move

    def __init__(self, board: Optional[CheckersBoard] = None, parent=None):
        super().__init__(parent)
        self.board: CheckersBoard = board if board is not None else CheckersBoard("american")
        self.white_at_bottom: bool = True
        self.interactive: bool = True
        self.human_colors = {1, -1}  # colores controlados por el usuario

        self.selected_sq: Optional[Tuple[int, int]] = None
        self.partial_path: List[Tuple[int, int]] = []  # para saltos paso a paso
        self.last_move: Optional[Move] = None
        self.hint_move: Optional[Move] = None

        self.setMinimumSize(320, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

    def set_board(self, board: CheckersBoard, *, reset_selection: bool = True) -> None:
        self.board = board
        if reset_selection:
            self.selected_sq = None
            self.partial_path = []
            self.hint_move = None
        self.update()

    def set_hint(self, move: Optional[Move]) -> None:
        self.hint_move = move
        self.update()

    def set_last_move(self, move: Optional[Move]) -> None:
        self.last_move = move
        self.update()

    def flip(self) -> None:
        self.white_at_bottom = not self.white_at_bottom
        self.update()

    def _board_geometry(self) -> Tuple[float, float, float, float]:
        margin = 22.0
        avail = min(self.width(), self.height()) - 2 * margin
        side = max(80.0, avail)
        ox = (self.width() - side) / 2.0
        oy = (self.height() - side) / 2.0
        cell = side / float(self.board.size)
        return ox, oy, side, cell

    def _sq_rect(self, r: int, c: int) -> QRectF:
        ox, oy, _, cell = self._board_geometry()
        sr, sc = board_to_screen_rc(r, c, self.board.size, self.white_at_bottom)
        return QRectF(ox + sc * cell, oy + sr * cell, cell, cell)

    def _pos_to_board_rc(self, pos: QPointF) -> Optional[Tuple[int, int]]:
        ox, oy, side, cell = self._board_geometry()
        if not (ox <= pos.x() < ox + side and oy <= pos.y() < oy + side):
            return None
        sc = int((pos.x() - ox) // cell)
        sr = int((pos.y() - oy) // cell)
        if not (0 <= sr < self.board.size and 0 <= sc < self.board.size):
            return None
        return screen_to_board_rc(sr, sc, self.board.size, self.white_at_bottom)

    def _matching_moves(self) -> List[Move]:
        if not self.partial_path:
            return []
        prefix = tuple(self.partial_path)
        k = len(prefix)
        return [m for m in self.board.legal_moves() if len(m.path) >= k and m.path[:k] == prefix]

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if not self.interactive or self.board.turn not in self.human_colors:
            return
        if self.board.is_game_over():
            return

        rc = self._pos_to_board_rc(event.position())
        if rc is None:
            self.selected_sq = None
            self.partial_path = []
            self.update()
            return

        legal = self.board.legal_moves()
        if not legal:
            return

        # 1. Si ya tenemos pieza seleccionada / camino parcial, probar completar o avanzar un salto
        if self.partial_path:
            candidates = self._matching_moves()
            # a) Coincidencia directa con destino final (si es única)
            direct = [m for m in candidates if m.end == rc]
            if len(direct) == 1:
                self._commit_move(direct[0])
                return

            # b) Avance paso a paso en captura múltiple
            step_idx = len(self.partial_path)
            step_matches = [m for m in candidates if len(m.path) > step_idx and m.path[step_idx] == rc]
            if step_matches:
                if len(step_matches) == 1 and len(step_matches[0].path) == step_idx + 1:
                    self._commit_move(step_matches[0])
                    return
                self.partial_path.append(rc)
                self.update()
                return

        # 2. Seleccionar una pieza propia que tenga jugadas legales
        piece = self.board.get(*rc)
        if piece != EMPTY and piece_color(piece) == self.board.turn:
            starts = [m for m in legal if m.start == rc]
            if starts:
                self.selected_sq = rc
                self.partial_path = [rc]
                self.update()
                return

        self.selected_sq = None
        self.partial_path = []
        self.update()

    def _commit_move(self, move: Move) -> None:
        self.selected_sq = None
        self.partial_path = []
        self.hint_move = None
        self.last_move = move
        self.move_played.emit(move)
        self.update()

    # ------------------------------------------------------------------ #
    # Dibujo del tablero y piezas
    # ------------------------------------------------------------------ #
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        ox, oy, side, cell = self._board_geometry()
        n = self.board.size

        # Marco exterior elegante
        frame_rect = QRectF(ox - 5, oy - 5, side + 10, side + 10)
        painter.setPen(QPen(QColor(71, 85, 105), 2.0))
        painter.setBrush(QBrush(QColor(30, 41, 59)))
        painter.drawRoundedRect(frame_rect, 8, 8)

        light_sq = QColor(238, 224, 198)
        dark_sq = QColor(124, 92, 66)

        # 1. Casillas
        for r in range(n):
            for c in range(n):
                rect = self._sq_rect(r, c)
                is_dark = (r + c) % 2 == self.board.dark_parity
                painter.fillRect(rect, dark_sq if is_dark else light_sq)

        # 2. Resaltar última jugada
        if self.last_move is not None:
            for idx, (r, c) in enumerate(self.last_move.path):
                rect = self._sq_rect(r, c)
                col = QColor(234, 179, 8, 95) if idx == 0 else QColor(250, 204, 21, 125)
                painter.fillRect(rect, col)

        # 3. Resaltar piezas con captura obligatoria si es turno del humano
        legal = self.board.legal_moves() if (self.interactive and self.board.turn in self.human_colors) else []
        forced_starts = {m.start for m in legal if m.is_capture}
        for r, c in forced_starts:
            rect = self._sq_rect(r, c).adjusted(2, 2, -2, -2)
            painter.setPen(QPen(QColor(245, 158, 11, 220), 2.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect, 5, 5)

        # 4. Resaltar selección y destinos legales
        if self.partial_path:
            for r, c in self.partial_path:
                rect = self._sq_rect(r, c)
                painter.fillRect(rect, QColor(56, 189, 248, 110))

            step_idx = len(self.partial_path)
            candidates = self._matching_moves()
            next_targets = set()
            final_targets = set()
            for m in candidates:
                if len(m.path) > step_idx:
                    next_targets.add(m.path[step_idx])
                final_targets.add(m.end)

            for tr, tc in final_targets | next_targets:
                rect = self._sq_rect(tr, tc)
                rad = cell * (0.20 if (tr, tc) in next_targets else 0.14)
                col = QColor(16, 185, 129, 210) if (tr, tc) in next_targets else QColor(56, 189, 248, 165)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(col))
                painter.drawEllipse(rect.center(), rad, rad)

        # 5. Fichas y Damas
        for r in range(n):
            for c in range(n):
                piece = self.board.get(r, c)
                if piece == EMPTY:
                    continue
                self._draw_piece(painter, self._sq_rect(r, c), piece)

        # 6. Flecha de pista de la IA (multi-tramo)
        if self.hint_move is not None:
            pts = [self._sq_rect(r, c).center() for r, c in self.hint_move.path]
            for a, b in zip(pts, pts[1:]):
                draw_arrow_segment(painter, a, b, QColor(34, 197, 94, 220), cell)

        # 7. Coordenadas en los bordes
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        painter.setPen(QColor(148, 163, 184))
        for i in range(n):
            # Filas (izquierda)
            row_num = (n - i) if self.white_at_bottom else (i + 1)
            painter.drawText(
                QRectF(ox - 20, oy + i * cell, 16, cell),
                Qt.AlignmentFlag.AlignCenter,
                str(row_num),
            )
            # Columnas (abajo)
            col_idx = i if self.white_at_bottom else (n - 1 - i)
            painter.drawText(
                QRectF(ox + i * cell, oy + side + 4, cell, 16),
                Qt.AlignmentFlag.AlignCenter,
                chr(ord("a") + col_idx),
            )

    def _draw_piece(self, painter: QPainter, rect: QRectF, piece: int) -> None:
        center = rect.center()
        rad = min(rect.width(), rect.height()) * 0.39
        white_side = piece in (WHITE_MAN, WHITE_KING)

        # Sombra suave
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor(0, 0, 0, 85)))
        painter.drawEllipse(QPointF(center.x() + 1.5, center.y() + 2.5), rad, rad)

        # Cuerpo con gradiente 3D
        grad = QRadialGradient(center.x() - rad * 0.25, center.y() - rad * 0.25, rad * 1.35)
        if white_side:
            grad.setColorAt(0.0, QColor(255, 253, 245))
            grad.setColorAt(0.7, QColor(232, 224, 206))
            grad.setColorAt(1.0, QColor(186, 174, 152))
            border_col = QColor(120, 110, 95)
            groove_col = QColor(185, 173, 150)
        else:
            grad.setColorAt(0.0, QColor(78, 86, 102))
            grad.setColorAt(0.55, QColor(34, 39, 48))
            grad.setColorAt(1.0, QColor(14, 17, 23))
            border_col = QColor(10, 12, 16)
            groove_col = QColor(88, 97, 114)

        painter.setPen(QPen(border_col, 1.8))
        painter.setBrush(QBrush(grad))
        painter.drawEllipse(center, rad, rad)

        # Anillo interior tallado típico de fichas de damas
        painter.setPen(QPen(groove_col, 1.4))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(center, rad * 0.72, rad * 0.72)

        # Corona dorada para Damas/Reyes
        if is_king(piece):
            self._draw_crown(painter, center, rad * 0.56)

    @staticmethod
    def _draw_crown(painter: QPainter, center: QPointF, r: float) -> None:
        cx, cy = center.x(), center.y()
        path = QPainterPath()
        path.moveTo(cx - r * 0.85, cy + r * 0.55)
        path.lineTo(cx - r * 0.95, cy - r * 0.35)
        path.lineTo(cx - r * 0.35, cy + r * 0.05)
        path.lineTo(cx, cy - r * 0.65)
        path.lineTo(cx + r * 0.35, cy + r * 0.05)
        path.lineTo(cx + r * 0.95, cy - r * 0.35)
        path.lineTo(cx + r * 0.85, cy + r * 0.55)
        path.closeSubpath()

        painter.setPen(QPen(QColor(146, 64, 14), 1.6))
        painter.setBrush(QBrush(QColor(250, 204, 21)))
        painter.drawPath(path)
