"""Overlay transparente click-through para sugerencias de Damas (simples y saltos múltiples)
y selector visual de región manual.
"""

from __future__ import annotations

import math
import sys
from typing import Optional, Tuple

from PyQt6.QtCore import QPointF, QRect, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QApplication, QWidget

from ..rules import Move
from ..vision.squares import board_to_screen_rc

THEMES = {
    "green": {
        "arrow": QColor(34, 197, 94, 235),
        "from_bg": QColor(234, 179, 8, 120),
        "from_border": QColor(202, 138, 4, 225),
        "to_bg": QColor(34, 197, 94, 150),
        "to_border": QColor(22, 163, 74, 255),
        "mid_bg": QColor(56, 189, 248, 130),
        "mid_border": QColor(14, 165, 233, 240),
    },
    "blue": {
        "arrow": QColor(56, 189, 248, 235),
        "from_bg": QColor(99, 102, 241, 120),
        "from_border": QColor(79, 70, 229, 230),
        "to_bg": QColor(56, 189, 248, 150),
        "to_border": QColor(2, 132, 199, 255),
        "mid_bg": QColor(129, 140, 248, 130),
        "mid_border": QColor(99, 102, 241, 240),
    },
    "gold": {
        "arrow": QColor(245, 158, 11, 235),
        "from_bg": QColor(251, 191, 36, 115),
        "from_border": QColor(217, 119, 6, 230),
        "to_bg": QColor(245, 158, 11, 155),
        "to_border": QColor(180, 83, 9, 255),
        "mid_bg": QColor(253, 224, 71, 125),
        "mid_border": QColor(202, 138, 4, 240),
    },
    "neon": {
        "arrow": QColor(192, 132, 252, 240),
        "from_bg": QColor(236, 72, 153, 120),
        "from_border": QColor(219, 39, 119, 230),
        "to_bg": QColor(168, 85, 247, 155),
        "to_border": QColor(147, 51, 234, 255),
        "mid_bg": QColor(56, 189, 248, 130),
        "mid_border": QColor(14, 165, 233, 240),
    },
}


def make_window_click_through(widget: QWidget) -> None:
    """Hace la ventana transparente a los clics y excluida de capturas de pantalla en Windows."""
    if sys.platform != "win32":
        return
    import ctypes

    hwnd = int(widget.winId())
    GWL_EXSTYLE = -20
    WS_EX_TRANSPARENT = 0x00000020
    WS_EX_LAYERED = 0x00080000

    user32 = ctypes.windll.user32
    try:
        get_long = user32.GetWindowLongPtrW
        set_long = user32.SetWindowLongPtrW
    except AttributeError:
        get_long = user32.GetWindowLongW
        set_long = user32.SetWindowLongW

    style = get_long(hwnd, GWL_EXSTYLE)
    set_long(hwnd, GWL_EXSTYLE, style | WS_EX_TRANSPARENT | WS_EX_LAYERED)

    # WDA_EXCLUDEFROMCAPTURE = 0x11: evita que DXCam/MSS capturen las flechas del overlay
    if hasattr(user32, "SetWindowDisplayAffinity"):
        try:
            user32.SetWindowDisplayAffinity(hwnd, 0x11)
        except Exception:
            pass


def draw_arrow_segment(
    painter: QPainter,
    p_start: QPointF,
    p_end: QPointF,
    color: QColor,
    sq_size: float,
) -> None:
    """Dibuja una flecha estilizada entre dos puntos de casillas."""
    dx = p_end.x() - p_start.x()
    dy = p_end.y() - p_start.y()
    dist = math.hypot(dx, dy)
    if dist < 10:
        return

    angle = math.atan2(dy, dx)
    shaft_w = max(6.0, sq_size * 0.16)
    head_len = max(14.0, sq_size * 0.36)
    head_w = max(18.0, sq_size * 0.44)

    margin_start = sq_size * 0.14
    margin_end = sq_size * 0.16

    x0 = p_start.x() + margin_start * math.cos(angle)
    y0 = p_start.y() + margin_start * math.sin(angle)
    x1 = p_end.x() - margin_end * math.cos(angle)
    y1 = p_end.y() - margin_end * math.sin(angle)

    actual_dist = math.hypot(x1 - x0, y1 - y0)
    if actual_dist < head_len:
        head_len = actual_dist * 0.55

    p_tip = QPointF(x1, y1)
    base_x = x1 - head_len * math.cos(angle)
    base_y = y1 - head_len * math.sin(angle)

    nx = -math.sin(angle)
    ny = math.cos(angle)

    path = QPainterPath()
    path.moveTo(QPointF(x0 + (shaft_w / 2.0) * nx, y0 + (shaft_w / 2.0) * ny))
    path.lineTo(QPointF(base_x + (shaft_w / 2.0) * nx, base_y + (shaft_w / 2.0) * ny))
    path.lineTo(QPointF(base_x + (head_w / 2.0) * nx, base_y + (head_w / 2.0) * ny))
    path.lineTo(p_tip)
    path.lineTo(QPointF(base_x - (head_w / 2.0) * nx, base_y - (head_w / 2.0) * ny))
    path.lineTo(QPointF(base_x - (shaft_w / 2.0) * nx, base_y - (shaft_w / 2.0) * ny))
    path.lineTo(QPointF(x0 - (shaft_w / 2.0) * nx, y0 - (shaft_w / 2.0) * ny))
    path.closeSubpath()

    painter.setPen(QPen(QColor(15, 23, 42, 210), 2.5, Qt.PenStyle.SolidLine))
    painter.setBrush(QBrush(color))
    painter.drawPath(path)


class CheckersOverlay(QWidget):
    """Overlay transparente sobre pantalla para sugerir jugadas y saltos múltiples de damas."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self.current_move: Optional[Move] = None
        self.eval_str: str = ""
        self.board_size: int = 8
        self.white_at_bottom: bool = True
        self.board_region: Optional[Tuple[int, int, int, int]] = None
        self.scale: float = 1.0

        self.show_arrow: bool = True
        self.show_squares: bool = True
        self.show_captures: bool = True
        self.show_badge: bool = True
        self.show_board_border: bool = True
        self.theme: str = "green"

        self._click_through_set = False

    def showEvent(self, event):
        super().showEvent(event)
        if not self._click_through_set:
            make_window_click_through(self)
            self._click_through_set = True

    def set_scale(self, scale: float) -> None:
        self.scale = max(0.1, scale)
        self.update()

    def set_board_region(self, region: Optional[Tuple[int, int, int, int]], board_size: int = 8) -> None:
        self.board_region = region
        self.board_size = board_size
        self.update()

    def set_suggestion(
        self,
        move: Optional[Move],
        board_size: int,
        white_at_bottom: bool,
        region: Tuple[int, int, int, int],
        scale: float = 1.0,
        eval_str: str = "",
    ) -> None:
        self.current_move = move
        self.board_size = board_size
        self.white_at_bottom = white_at_bottom
        self.board_region = region
        self.scale = max(0.1, scale)
        self.eval_str = eval_str
        self.update()

    def clear_suggestion(self) -> None:
        self.current_move = None
        self.eval_str = ""
        self.update()

    def _square_rect(self, row: int, col: int) -> Optional[QRectF]:
        if not self.board_region:
            return None
        left, top, right, bottom = self.board_region
        s = self.scale
        l, t, r, b = left / s, top / s, right / s, bottom / s
        w = (r - l) / float(self.board_size)
        h = (b - t) / float(self.board_size)
        sr, sc = board_to_screen_rc(row, col, self.board_size, self.white_at_bottom)
        return QRectF(l + sc * w, t + sr * h, w, h)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # 1. Marco del tablero detectado
        if self.show_board_border and self.board_region:
            left, top, right, bottom = self.board_region
            s = self.scale
            bx, by = left / s, top / s
            bw, bh = (right - left) / s, (bottom - top) / s
            painter.setPen(QPen(QColor(56, 189, 248, 175), 2.5, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRectF(bx - 4, by - 4, bw + 8, bh + 8), 8, 8)

        if self.current_move is None or self.board_region is None:
            return

        mv = self.current_move
        style = THEMES.get(self.theme, THEMES["green"])
        rects = [self._square_rect(r, c) for r, c in mv.path]
        if any(rc is None for rc in rects):
            return

        # 2. Casillas resaltadas (origen, pasos intermedios y destino)
        if self.show_squares:
            pad = 2.0
            # Origen
            painter.setPen(QPen(style["from_border"], 2.5))
            painter.setBrush(QBrush(style["from_bg"]))
            painter.drawRoundedRect(rects[0].adjusted(pad, pad, -pad, -pad), 6, 6)

            # Pasos intermedios en capturas múltiples
            for idx, r_mid in enumerate(rects[1:-1], start=1):
                painter.setPen(QPen(style["mid_border"], 2.2))
                painter.setBrush(QBrush(style["mid_bg"]))
                painter.drawRoundedRect(r_mid.adjusted(pad, pad, -pad, -pad), 6, 6)

            # Destino final
            painter.setPen(QPen(style["to_border"], 3.0))
            painter.setBrush(QBrush(style["to_bg"]))
            painter.drawRoundedRect(rects[-1].adjusted(pad, pad, -pad, -pad), 6, 6)

        # 3. Marcadores de fichas capturadas
        if self.show_captures and mv.captured:
            for cr, cc in mv.captured:
                crect = self._square_rect(cr, cc)
                if crect is None:
                    continue
                rad = min(crect.width(), crect.height()) * 0.28
                c = crect.center()
                painter.setPen(QPen(QColor(239, 68, 68, 235), 3.0))
                painter.setBrush(QBrush(QColor(239, 68, 68, 70)))
                painter.drawEllipse(c, rad, rad)
                d = rad * 0.55
                painter.drawLine(QPointF(c.x() - d, c.y() - d), QPointF(c.x() + d, c.y() + d))
                painter.drawLine(QPointF(c.x() + d, c.y() - d), QPointF(c.x() - d, c.y() + d))

        # 4. Flechas multi-tramo
        if self.show_arrow:
            sq_size = rects[-1].width()
            for a, b in zip(rects, rects[1:]):
                draw_arrow_segment(painter, a.center(), b.center(), style["arrow"], sq_size)

            # Numerar pasos intermedios en saltos múltiples
            if len(rects) > 2:
                painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
                for step_idx, r_mid in enumerate(rects[1:-1], start=1):
                    c = r_mid.center()
                    painter.setPen(QPen(QColor(255, 255, 255, 230), 1.5))
                    painter.setBrush(QBrush(QColor(15, 23, 42, 220)))
                    painter.drawEllipse(c, 10, 10)
                    painter.setPen(QColor(255, 255, 255))
                    painter.drawText(QRectF(c.x() - 10, c.y() - 10, 20, 20), Qt.AlignmentFlag.AlignCenter, str(step_idx))

        # 5. Badge de notación y evaluación
        if self.show_badge:
            label = mv.to_algebraic(self.board_size)
            if self.eval_str:
                label = f"{label}  ({self.eval_str})"
            self._draw_badge(painter, rects[-1], label, style["to_border"])

    def _draw_badge(self, painter: QPainter, target_rect: QRectF, text: str, bg_color: QColor) -> None:
        font = QFont("Segoe UI", 10, QFont.Weight.Bold)
        painter.setFont(font)
        fm = painter.fontMetrics()
        badge_w = max(72, fm.horizontalAdvance(text) + 18)
        badge_h = 24
        bx = target_rect.center().x() - badge_w / 2.0
        by = target_rect.top() - badge_h - 4
        if by < 10:
            by = target_rect.bottom() + 4

        badge_rect = QRectF(bx, by, badge_w, badge_h)
        painter.setPen(QPen(QColor(255, 255, 255, 225), 1.5))
        painter.setBrush(QBrush(bg_color))
        painter.drawRoundedRect(badge_rect, 6, 6)
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, text)
