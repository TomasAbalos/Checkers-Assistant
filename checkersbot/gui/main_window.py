"""Ventana principal PyQt6 de Checkers Assistant.

Incluye:
  - Pestaña 'Practicar vs IA': tablero interactivo 8×8 / 10×10 con pistas, barra de evaluación y deshacer.
  - Pestaña 'Asistente Overlay': detección automática o manual de tablero en pantalla + flechas multi-salto.
  - Pestaña 'Motor y Variante': selección de las 4 variantes de damas, dificultad, tiempo y profundidad.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import List, Optional, Tuple

from PyQt6.QtCore import QThread, Qt, pyqtSignal
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..capture import get_capturer
from ..engine.ai import CheckersAI, DIFFICULTY_PRESETS, SearchResult
from ..game import CheckersSession
from ..rules import BLACK, WHITE, VARIANTS, CheckersBoard, Move, get_variant
from ..vision.recognizer import CheckersRecognizer
from .board_widget import CheckersBoardWidget
from .overlay import CheckersOverlay

LOG_DIR = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "CheckersAssistant"
LOG_FILE = LOG_DIR / "checkers_assistant.log"
_log_lock = threading.Lock()


def get_base_path() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[2]

VARIANT_ORDER = ["american", "spanish", "brazilian", "international"]


def write_log(msg: str) -> None:
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with _log_lock, open(LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}\n")
    except Exception:
        pass


def log_exception(context: str, exc: BaseException) -> None:
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    write_log(f"{context}: {exc}\n{tb}")


# --------------------------------------------------------------------------- #
# Workers en segundo plano (sin congelar la GUI)
# --------------------------------------------------------------------------- #
class AIThinkWorker(QThread):
    """Calcula una jugada o pista de IA en segundo plano para el tablero de práctica."""

    sig_result = pyqtSignal(object, bool)  # (SearchResult, is_hint)

    def __init__(
        self,
        ai: CheckersAI,
        board: CheckersBoard,
        *,
        difficulty: int,
        depth_mode: bool,
        depth: int,
        move_time: float,
        is_hint: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self.ai = ai
        self.board = board.copy()
        self.difficulty = difficulty
        self.depth_mode = depth_mode
        self.depth = depth
        self.move_time = move_time
        self.is_hint = is_hint

    def run(self):
        if self.depth_mode:
            res = self.ai.best_move(self.board, depth=self.depth, difficulty=self.difficulty)
        else:
            res = self.ai.best_move(self.board, move_time=self.move_time, difficulty=self.difficulty)
        self.sig_result.emit(res, self.is_hint)


class OverlayWorker(QThread):
    """Hilo del Modo Asistente / Overlay sobre un tablero visible en pantalla."""

    sig_status = pyqtSignal(str)
    sig_board_detected = pyqtSignal(tuple, int)
    sig_suggest_move = pyqtSignal(object, int, bool, tuple, object)
    sig_clear_suggestion = pyqtSignal()
    sig_position_update = pyqtSignal(str)
    sig_log = pyqtSignal(str)
    sig_finished = pyqtSignal(str)
    sig_error = pyqtSignal(str)

    def __init__(
        self,
        *,
        variant: str,
        difficulty: int,
        depth: int,
        move_time: float,
        depth_mode: bool,
        capture_backend: str,
        turn_choice: str,
        initial_turn: str,
        parent=None,
    ):
        super().__init__(parent)
        self.variant = variant
        self.difficulty = difficulty
        self.depth = depth
        self.move_time = move_time
        self.depth_mode = depth_mode
        self.capture_backend = capture_backend
        self.turn_choice = turn_choice
        self.initial_turn = initial_turn

        self.session: Optional[CheckersSession] = None
        self.capturer = None
        self._is_stopped = False

    def stop(self):
        self._is_stopped = True
        if self.session:
            self.session.stop()

    def run(self):
        spec = get_variant(self.variant)
        self.sig_log.emit(f"Iniciando Asistente de Damas ({spec.name})...")
        self.sig_status.emit("Iniciando captura de pantalla y motor de IA...")

        try:
            self.capturer = get_capturer(self.capture_backend)
            self.sig_log.emit(f"Capturador activo: {self.capturer.name} (escala {self.capturer.scale:.2f})")
        except Exception as exc:
            self.sig_error.emit(f"Error al iniciar captura de pantalla: {exc}")
            return

        try:
            ai = CheckersAI(difficulty=self.difficulty)
            recognizer = CheckersRecognizer()

            white_override = None
            if self.turn_choice == "white":
                white_override = True
            elif self.turn_choice == "black":
                white_override = False

            def on_board_det(region):
                self.sig_board_detected.emit(region, spec.size)
                self.sig_status.emit(f"Tablero {spec.size}×{spec.size} detectado: {region}")

            def on_suggest(move, white_bottom, region, result):
                self.sig_suggest_move.emit(move, spec.size, white_bottom, region, result)
                self.sig_status.emit(
                    f"🎯 Tu turno: {move.to_algebraic(spec.size)} ({result.score_text})"
                )

            def on_clear():
                self.sig_clear_suggestion.emit()
                self.sig_status.emit("⏳ Esperando jugada del rival...")

            def on_pos_update(board, _white_bottom):
                self.sig_position_update.emit(board.to_compact_str())

            def log_fn(*args):
                msg = " ".join(str(a) for a in args)
                self.sig_log.emit(msg)
                write_log(msg)

            self.session = CheckersSession(
                capturer=self.capturer,
                ai=ai,
                recognizer=recognizer,
                variant=self.variant,
                depth_mode=self.depth_mode,
                depth=self.depth,
                move_time=self.move_time,
                difficulty=self.difficulty,
                white_at_bottom=white_override,
                initial_turn=self.initial_turn,
                on_board_detected=on_board_det,
                on_suggest_move=on_suggest,
                on_clear_suggestion=on_clear,
                on_position_update=on_pos_update,
                log=log_fn,
            )

            self.sig_status.emit(f"🔍 Buscando tablero de damas {spec.size}×{spec.size} en pantalla...")
            failures = 0
            while not self._is_stopped:
                try:
                    self.session.run()
                    break
                except Exception as exc:
                    if self._is_stopped:
                        break
                    failures += 1
                    log_exception("Fallo en sesión overlay", exc)
                    if failures > 4:
                        raise
                    self.sig_clear_suggestion.emit()
                    self.sig_status.emit(f"⚠️ Problema ({exc}). Reintentando ({failures}/4)...")
                    time.sleep(1.2)
                    self.session.region = None

            if not self._is_stopped:
                self.sig_finished.emit("Partida finalizada.")
            else:
                self.sig_finished.emit("Sesión detenida por el usuario.")
        except Exception as exc:
            if not self._is_stopped:
                log_exception("Error fatal en sesión overlay", exc)
                self.sig_error.emit(f"Error durante el asistente:\n{exc}\n\nLog: {LOG_FILE}")
        finally:
            if self.capturer:
                try:
                    self.capturer.close()
                except Exception:
                    pass


# --------------------------------------------------------------------------- #
# Ventana Principal
# --------------------------------------------------------------------------- #
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Checkers Assistant — Damas IA & Overlay")
        self.resize(960, 660)
        self.setMinimumSize(620, 480)

        for name in ("icon.png", "icon.ico"):
            icon_path = get_base_path() / "assets" / name
            if icon_path.is_file():
                self.setWindowIcon(QIcon(str(icon_path)))
                break

        self.overlay: Optional[CheckersOverlay] = None
        self.overlay_worker: Optional[OverlayWorker] = None
        self.ai_worker: Optional[AIThinkWorker] = None

        self.practice_ai = CheckersAI(difficulty=4)
        self.practice_board = CheckersBoard("american")

        self._setup_ui()
        self._apply_styles()
        self._init_overlay()
        self._refresh_variant_summary()
        self._update_practice_status()

    def _init_overlay(self):
        self.overlay = CheckersOverlay()
        screen = QApplication.primaryScreen()
        if screen:
            self.overlay.setGeometry(screen.geometry())
        self.overlay.show()

    def _setup_ui(self):
        central = QWidget()
        central.setObjectName("CentralWidget")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        # Cabecera
        header = QFrame()
        header.setObjectName("HeaderFrame")
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(14, 10, 14, 10)

        title_col = QVBoxLayout()
        title_lbl = QLabel("🏁 Checkers Assistant")
        title_lbl.setObjectName("MainTitle")
        sub_lbl = QLabel(
            "Asistente visual multi-variante para Damas • Tablero de práctica offline + Overlay con motor IA integrado"
        )
        sub_lbl.setObjectName("Subtitle")
        sub_lbl.setWordWrap(True)
        title_col.addWidget(title_lbl)
        title_col.addWidget(sub_lbl)
        h_layout.addLayout(title_col, 1)

        self.status_badge = QLabel("Listo")
        self.status_badge.setObjectName("StatusBadge")
        h_layout.addWidget(self.status_badge, 0, Qt.AlignmentFlag.AlignVCenter)
        root.addWidget(header)

        # Pestañas principales
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_practice_tab(), "🎲 Practicar vs IA")
        self.tabs.addTab(self._build_overlay_tab(), "🎯 Asistente / Overlay")
        self.tabs.addTab(self._build_engine_tab(), "⚙️ Motor y Variante")
        root.addWidget(self.tabs, 1)

    # ------------------------------------------------------------------ #
    # Pestaña 1: Tablero de práctica integrado
    # ------------------------------------------------------------------ #
    def _build_practice_tab(self) -> QWidget:
        tab = QWidget()
        layout = QHBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(12)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Izquierda: tablero interactivo
        board_container = QWidget()
        bc_layout = QVBoxLayout(board_container)
        bc_layout.setContentsMargins(4, 4, 4, 4)
        self.board_widget = CheckersBoardWidget(self.practice_board)
        self.board_widget.move_played.connect(self._on_human_move)
        bc_layout.addWidget(self.board_widget, 1)
        splitter.addWidget(board_container)

        # Derecha: panel de control e historial
        side = QWidget()
        side.setMinimumWidth(260)
        s_layout = QVBoxLayout(side)
        s_layout.setContentsMargins(4, 4, 4, 4)
        s_layout.setSpacing(8)

        # Turno y evaluación
        info_box = QFrame()
        info_box.setObjectName("InfoFrame")
        ib = QVBoxLayout(info_box)
        ib.setSpacing(6)

        self.lbl_practice_turn = QLabel("Turno: Blancas")
        self.lbl_practice_turn.setObjectName("MoveSuggestion")
        self.lbl_practice_turn.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ib.addWidget(self.lbl_practice_turn)

        self.lbl_practice_counts = QLabel("Blancas: 12  •  Negras: 12")
        self.lbl_practice_counts.setObjectName("FenLabel")
        self.lbl_practice_counts.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ib.addWidget(self.lbl_practice_counts)

        self.eval_bar = QProgressBar()
        self.eval_bar.setRange(0, 100)
        self.eval_bar.setValue(50)
        self.eval_bar.setTextVisible(True)
        self.eval_bar.setFormat("Eval: 0.0")
        ib.addWidget(self.eval_bar)
        s_layout.addWidget(info_box)

        # Opciones rápidas de partida
        cfg_box = QGroupBox("Partida Offline")
        cfg_grid = QGridLayout(cfg_box)

        cfg_grid.addWidget(QLabel("Variante:"), 0, 0)
        self.combo_practice_variant = QComboBox()
        for vid in VARIANT_ORDER:
            self.combo_practice_variant.addItem(VARIANTS[vid].name, vid)
        self.combo_practice_variant.currentIndexChanged.connect(self._on_practice_variant_changed)
        cfg_grid.addWidget(self.combo_practice_variant, 0, 1)

        cfg_grid.addWidget(QLabel("Modo:"), 1, 0)
        self.combo_practice_mode = QComboBox()
        self.combo_practice_mode.addItems([
            "Jugar con Blancas vs IA",
            "Jugar con Negras vs IA",
            "2 Jugadores (Local)",
        ])
        self.combo_practice_mode.currentIndexChanged.connect(self._on_practice_mode_changed)
        cfg_grid.addWidget(self.combo_practice_mode, 1, 1)

        cfg_grid.addWidget(QLabel("Dificultad IA:"), 2, 0)
        self.combo_practice_diff = QComboBox()
        for lvl in range(1, 6):
            self.combo_practice_diff.addItem(f"Nivel {lvl}: {DIFFICULTY_PRESETS[lvl]['name']}", lvl)
        self.combo_practice_diff.setCurrentIndex(3)  # Nivel 4 Maestro
        self.combo_practice_diff.currentIndexChanged.connect(self._sync_difficulty_from_practice)
        cfg_grid.addWidget(self.combo_practice_diff, 2, 1)
        s_layout.addWidget(cfg_box)

        # Botones de acción
        btn_grid = QGridLayout()
        self.btn_new_game = QPushButton("🆕 Nueva Partida")
        self.btn_new_game.setObjectName("StartButton")
        self.btn_new_game.clicked.connect(self._new_practice_game)

        self.btn_hint = QPushButton("💡 Pista IA")
        self.btn_hint.clicked.connect(self._request_practice_hint)

        self.btn_undo = QPushButton("↩ Deshacer")
        self.btn_undo.clicked.connect(self._undo_practice_move)

        self.btn_flip = QPushButton("🔄 Girar")
        self.btn_flip.clicked.connect(self.board_widget.flip)

        btn_grid.addWidget(self.btn_new_game, 0, 0, 1, 2)
        btn_grid.addWidget(self.btn_hint, 1, 0)
        btn_grid.addWidget(self.btn_undo, 1, 1)
        btn_grid.addWidget(self.btn_flip, 2, 0, 1, 2)
        s_layout.addLayout(btn_grid)
        s_layout.addStretch(1)

        splitter.addWidget(side)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter)
        return tab

    # ------------------------------------------------------------------ #
    # Pestaña 2: Modo Asistente / Overlay en Pantalla
    # ------------------------------------------------------------------ #
    def _build_overlay_tab(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setSpacing(10)

        # Opciones visuales del overlay
        vis_box = QGroupBox("Visualización del Overlay (F6: ocultar/mostrar • F7: re-sincronizar • F8: iniciar/detener)")
        v_grid = QGridLayout(vis_box)

        self.cb_arrow = QCheckBox("Dibujar flechas (incluye saltos múltiples)")
        self.cb_arrow.setChecked(True)
        self.cb_arrow.toggled.connect(self._update_overlay_settings)

        self.cb_squares = QCheckBox("Resaltar origen, pasos intermedios y destino")
        self.cb_squares.setChecked(True)
        self.cb_squares.toggled.connect(self._update_overlay_settings)

        self.cb_captures = QCheckBox("Marcar fichas capturadas (×)")
        self.cb_captures.setChecked(True)
        self.cb_captures.toggled.connect(self._update_overlay_settings)

        self.cb_badge = QCheckBox("Mostrar etiqueta de notación y evaluación")
        self.cb_badge.setChecked(True)
        self.cb_badge.toggled.connect(self._update_overlay_settings)

        self.cb_border = QCheckBox("Mostrar marco del tablero detectado")
        self.cb_border.setChecked(True)
        self.cb_border.toggled.connect(self._update_overlay_settings)

        self.cb_sound = QCheckBox("🔊 Sonido al sugerir jugada")
        self.cb_sound.setChecked(True)

        v_grid.addWidget(self.cb_arrow, 0, 0)
        v_grid.addWidget(self.cb_squares, 0, 1)
        v_grid.addWidget(self.cb_captures, 1, 0)
        v_grid.addWidget(self.cb_badge, 1, 1)
        v_grid.addWidget(self.cb_border, 2, 0)
        v_grid.addWidget(self.cb_sound, 2, 1)

        v_grid.addWidget(QLabel("Color del Overlay:"), 3, 0)
        self.combo_theme = QComboBox()
        self.combo_theme.addItems(["Verde Clásico", "Azul Moderno", "Dorado / Ámbar", "Neón Púrpura"])
        self.combo_theme.currentIndexChanged.connect(self._update_overlay_settings)
        v_grid.addWidget(self.combo_theme, 3, 1)
        layout.addWidget(vis_box)

        # Configuración de partida en pantalla
        game_box = QGroupBox("Turno y Perspectiva en Pantalla")
        g_grid = QGridLayout(game_box)

        g_grid.addWidget(QLabel("Tu bando (abajo):"), 0, 0)
        self.combo_turn = QComboBox()
        self.combo_turn.addItems([
            "Auto-detectar (lado inferior)",
            "Fichas Claras / Blancas",
            "Fichas Oscuras / Negras",
        ])
        g_grid.addWidget(self.combo_turn, 0, 1)

        g_grid.addWidget(QLabel("¿Quién mueve al iniciar?:"), 1, 0)
        self.combo_initial_turn = QComboBox()
        self.combo_initial_turn.addItems([
            "🎯 Es mi turno (sugerir ya)",
            "⏳ Turno del rival (esperar jugada)",
            "⚪ Mueven Blancas",
            "⚫ Mueven Negras",
        ])
        g_grid.addWidget(self.combo_initial_turn, 1, 1)
        layout.addWidget(game_box)

        # Panel de sugerencia activa
        info = QFrame()
        info.setObjectName("InfoFrame")
        il = QVBoxLayout(info)
        self.lbl_overlay_move = QLabel("Sugerencia: —")
        self.lbl_overlay_move.setObjectName("MoveSuggestion")
        self.lbl_overlay_move.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_overlay_pos = QLabel("Posición: Sin tablero detectado")
        self.lbl_overlay_pos.setObjectName("FenLabel")
        self.lbl_overlay_pos.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_overlay_pos.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        il.addWidget(self.lbl_overlay_move)
        il.addWidget(self.lbl_overlay_pos)
        layout.addWidget(info)

        # Botones Start / Stop
        btn_row = QHBoxLayout()
        self.btn_start_overlay = QPushButton("▶ Iniciar Asistente Overlay")
        self.btn_start_overlay.setObjectName("StartButton")
        self.btn_start_overlay.clicked.connect(self._start_overlay)

        self.btn_stop_overlay = QPushButton("⏹ Detener")
        self.btn_stop_overlay.setObjectName("StopButton")
        self.btn_stop_overlay.setEnabled(False)
        self.btn_stop_overlay.clicked.connect(self._stop_overlay)

        btn_row.addWidget(self.btn_start_overlay, 2)
        btn_row.addWidget(self.btn_stop_overlay, 1)
        layout.addLayout(btn_row)
        layout.addStretch(1)

        return self._make_scrollable(content)

    # ------------------------------------------------------------------ #
    # Pestaña 3: Motor y Variante
    # ------------------------------------------------------------------ #
    def _build_engine_tab(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setSpacing(10)

        var_box = QGroupBox("Variante de Damas Activa")
        vg = QVBoxLayout(var_box)
        self.combo_engine_variant = QComboBox()
        for vid in VARIANT_ORDER:
            self.combo_engine_variant.addItem(VARIANTS[vid].name, vid)
        self.combo_engine_variant.currentIndexChanged.connect(self._on_engine_variant_changed)
        vg.addWidget(self.combo_engine_variant)

        self.lbl_variant_rules = QLabel()
        self.lbl_variant_rules.setWordWrap(True)
        self.lbl_variant_rules.setObjectName("Subtitle")
        vg.addWidget(self.lbl_variant_rules)
        layout.addWidget(var_box)

        eng_box = QGroupBox("Parámetros del Motor IA Integrado (Alpha-Beta + Zobrist)")
        eg = QGridLayout(eng_box)

        eg.addWidget(QLabel("Nivel de dificultad:"), 0, 0)
        self.combo_engine_diff = QComboBox()
        for lvl in range(1, 6):
            self.combo_engine_diff.addItem(f"Nivel {lvl}: {DIFFICULTY_PRESETS[lvl]['name']}", lvl)
        self.combo_engine_diff.setCurrentIndex(3)
        self.combo_engine_diff.currentIndexChanged.connect(self._sync_difficulty_from_engine)
        eg.addWidget(self.combo_engine_diff, 0, 1, 1, 3)

        eg.addWidget(QLabel("Tiempo por jugada (s):"), 1, 0)
        self.spin_time = QDoubleSpinBox()
        self.spin_time.setRange(0.05, 10.0)
        self.spin_time.setSingleStep(0.1)
        self.spin_time.setValue(0.50)
        eg.addWidget(self.spin_time, 1, 1)

        eg.addWidget(QLabel("Profundidad fija:"), 1, 2)
        self.spin_depth = QSpinBox()
        self.spin_depth.setRange(1, 16)
        self.spin_depth.setValue(8)
        eg.addWidget(self.spin_depth, 1, 3)

        self.cb_depth_mode = QCheckBox("Usar profundidad fija (ignorar límite de tiempo)")
        eg.addWidget(self.cb_depth_mode, 2, 0, 1, 4)

        eg.addWidget(QLabel("Backend de captura:"), 3, 0)
        self.combo_capture = QComboBox()
        self.combo_capture.addItems(["auto", "dxcam", "mss"])
        eg.addWidget(self.combo_capture, 3, 1)

        layout.addWidget(eng_box)
        layout.addStretch(1)
        return self._make_scrollable(content)

    @staticmethod
    def _make_scrollable(widget: QWidget) -> QScrollArea:
        area = QScrollArea()
        area.setWidget(widget)
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setStyleSheet(
            "QScrollArea { background: transparent; } "
            "QScrollArea > QWidget > QWidget { background: transparent; }"
        )
        return area

    # ------------------------------------------------------------------ #
    # Sincronización de Variante y Dificultad
    # ------------------------------------------------------------------ #
    def _active_variant_id(self) -> str:
        return self.combo_engine_variant.currentData() or "american"

    def _active_difficulty(self) -> int:
        return int(self.combo_engine_diff.currentData() or 4)

    def _on_practice_variant_changed(self, idx: int):
        if self.combo_engine_variant.currentIndex() != idx:
            self.combo_engine_variant.blockSignals(True)
            self.combo_engine_variant.setCurrentIndex(idx)
            self.combo_engine_variant.blockSignals(False)
        self._refresh_variant_summary()
        self._new_practice_game()

    def _on_engine_variant_changed(self, idx: int):
        if self.combo_practice_variant.currentIndex() != idx:
            self.combo_practice_variant.blockSignals(True)
            self.combo_practice_variant.setCurrentIndex(idx)
            self.combo_practice_variant.blockSignals(False)
        self._refresh_variant_summary()
        self._new_practice_game()

    def _sync_difficulty_from_practice(self, idx: int):
        self.combo_engine_diff.blockSignals(True)
        self.combo_engine_diff.setCurrentIndex(idx)
        self.combo_engine_diff.blockSignals(False)
        self.practice_ai.difficulty = self._active_difficulty()

    def _sync_difficulty_from_engine(self, idx: int):
        self.combo_practice_diff.blockSignals(True)
        self.combo_practice_diff.setCurrentIndex(idx)
        self.combo_practice_diff.blockSignals(False)
        self.practice_ai.difficulty = self._active_difficulty()

    def _refresh_variant_summary(self):
        spec = get_variant(self._active_variant_id())
        rey = "Volador (toda la diagonal)" if spec.flying_kings else "1 casilla en diagonal"
        atras = "Sí" if spec.men_capture_backwards else "Solo hacia adelante"
        mayoria = "Máxima cantidad" + (" + calidad (damas)" if spec.quality_capture else "") if spec.majority_capture else "Cualquier cadena completa"
        coronacion = "Detiene el salto" if spec.promote_mid_jump_stops else "Solo si termina en fila de corona"
        self.lbl_variant_rules.setText(
            f"• Tablero: {spec.size}×{spec.size} ({spec.start_rows} filas por bando)\n"
            f"• Dama / Rey: {rey}\n"
            f"• Peón captura hacia atrás: {atras}\n"
            f"• Regla de captura obligatoria: {mayoria}\n"
            f"• Coronación en salto múltiple: {coronacion}"
        )

    # ------------------------------------------------------------------ #
    # Lógica del Tablero de Práctica
    # ------------------------------------------------------------------ #
    def _on_practice_mode_changed(self):
        idx = self.combo_practice_mode.currentIndex()
        if idx == 0:  # Blancas vs IA
            self.board_widget.human_colors = {WHITE}
            self.board_widget.white_at_bottom = True
        elif idx == 1:  # Negras vs IA
            self.board_widget.human_colors = {BLACK}
            self.board_widget.white_at_bottom = False
        else:  # 2 jugadores
            self.board_widget.human_colors = {WHITE, BLACK}
        self.board_widget.update()
        self._maybe_trigger_ai_move()

    def _new_practice_game(self):
        self._cancel_ai_think()
        self.practice_board = CheckersBoard(self._active_variant_id())
        self.practice_ai.clear_cache()
        self.board_widget.set_last_move(None)
        self.board_widget.set_board(self.practice_board)
        self._on_practice_mode_changed()
        self._update_practice_status()

    def _cancel_ai_think(self):
        if self.ai_worker and self.ai_worker.isRunning():
            self.practice_ai.stop()
            self.ai_worker.wait(1500)

    def _on_human_move(self, move: Move):
        self._apply_practice_move(move)
        self._maybe_trigger_ai_move()

    def _apply_practice_move(self, move: Move):
        self.practice_board.push(move)
        self.board_widget.set_last_move(move)
        self.board_widget.set_board(self.practice_board)
        self._update_practice_status()

    def _maybe_trigger_ai_move(self):
        if self.practice_board.is_game_over():
            return
        if self.practice_board.turn in self.board_widget.human_colors:
            return
        self._launch_ai_think(is_hint=False)

    def _request_practice_hint(self):
        if self.practice_board.is_game_over():
            return
        self._launch_ai_think(is_hint=True)

    def _launch_ai_think(self, is_hint: bool):
        self._cancel_ai_think()
        self.board_widget.interactive = is_hint
        self.lbl_practice_turn.setText("🧠 Calculando pista..." if is_hint else "🤖 IA pensando...")
        self.ai_worker = AIThinkWorker(
            self.practice_ai,
            self.practice_board,
            difficulty=self._active_difficulty(),
            depth_mode=self.cb_depth_mode.isChecked(),
            depth=self.spin_depth.value(),
            move_time=self.spin_time.value(),
            is_hint=is_hint,
        )
        self.ai_worker.sig_result.connect(self._on_ai_result)
        self.ai_worker.start()

    def _on_ai_result(self, res: SearchResult, is_hint: bool):
        self.board_widget.interactive = True
        self._update_eval_bar(res)
        if res.move is None:
            self._update_practice_status()
            return
        if is_hint:
            self.board_widget.set_hint(res.move)
            self.lbl_practice_turn.setText(
                f"💡 Pista: {res.move.to_algebraic(self.practice_board.size)} ({res.score_text})"
            )
        else:
            self._apply_practice_move(res.move)

    def _undo_practice_move(self):
        self._cancel_ai_think()
        # Si juega contra IA, deshacer 2 plies (respuesta IA + jugada humana) si corresponde
        hist_len = len(self.practice_board._history)
        steps = 2 if (len(self.board_widget.human_colors) == 1 and hist_len >= 2) else 1
        for _ in range(steps):
            try:
                self.practice_board.pop()
            except IndexError:
                break
        self.board_widget.set_last_move(None)
        self.board_widget.set_board(self.practice_board)
        self._update_practice_status()

    def _update_eval_bar(self, res: SearchResult):
        white_cp = res.score_cp if self.practice_board.turn == WHITE else -res.score_cp
        pct = max(2, min(98, int(50 + white_cp / 12.0)))
        self.eval_bar.setValue(pct)
        self.eval_bar.setFormat(f"Eval: {res.score_text}  (prof {res.depth} • {res.elapsed:.2f}s)")

    def _update_practice_status(self):
        wm, wk, bm, bk = self.practice_board.piece_counts()
        self.lbl_practice_counts.setText(
            f"⚪ Blancas: {wm + wk} ({wk}👑)   •   ⚫ Negras: {bm + bk} ({bk}👑)"
        )
        if self.practice_board.is_game_over():
            self.lbl_practice_turn.setText(f"🏁 {self.practice_board.result_text()}")
            self.lbl_practice_turn.setStyleSheet("color: #F59E0B; font-weight: bold; font-size: 16px;")
        else:
            turn_txt = "⚪ Blancas" if self.practice_board.turn == WHITE else "⚫ Negras"
            must_cap = any(m.is_capture for m in self.practice_board.legal_moves())
            extra = " (¡Captura obligatoria!)" if must_cap else ""
            self.lbl_practice_turn.setText(f"Turno: {turn_txt}{extra}")
            self.lbl_practice_turn.setStyleSheet("color: #10B981; font-weight: bold; font-size: 16px;")

    # ------------------------------------------------------------------ #
    # Lógica del Modo Asistente / Overlay
    # ------------------------------------------------------------------ #
    def _update_overlay_settings(self):
        if not self.overlay:
            return
        self.overlay.show_arrow = self.cb_arrow.isChecked()
        self.overlay.show_squares = self.cb_squares.isChecked()
        self.overlay.show_captures = self.cb_captures.isChecked()
        self.overlay.show_badge = self.cb_badge.isChecked()
        self.overlay.show_board_border = self.cb_border.isChecked()
        theme_names = ["green", "blue", "gold", "neon"]
        idx = self.combo_theme.currentIndex()
        self.overlay.theme = theme_names[idx] if idx < len(theme_names) else "green"
        self.overlay.update()

    def _start_overlay(self):
        self._update_overlay_settings()
        turn_map = {0: "auto", 1: "white", 2: "black"}
        init_map = {0: "my_turn", 1: "opponent_turn", 2: "white", 3: "black"}

        self.btn_start_overlay.setEnabled(False)
        self.btn_stop_overlay.setEnabled(True)
        self.status_badge.setText("Overlay Activo")
        self.status_badge.setStyleSheet("background-color: #10B981; color: white;")

        self.overlay_worker = OverlayWorker(
            variant=self._active_variant_id(),
            difficulty=self._active_difficulty(),
            depth=self.spin_depth.value(),
            move_time=self.spin_time.value(),
            depth_mode=self.cb_depth_mode.isChecked(),
            capture_backend=self.combo_capture.currentText(),
            turn_choice=turn_map[self.combo_turn.currentIndex()],
            initial_turn=init_map[self.combo_initial_turn.currentIndex()],
        )
        self.overlay_worker.sig_status.connect(lambda t: self.statusBar().showMessage(t))
        self.overlay_worker.sig_board_detected.connect(self._on_board_detected)
        self.overlay_worker.sig_suggest_move.connect(self._on_overlay_suggest)
        self.overlay_worker.sig_clear_suggestion.connect(self._on_overlay_clear)
        self.overlay_worker.sig_position_update.connect(
            lambda txt: self.lbl_overlay_pos.setText(f"Posición: {txt}")
        )
        self.overlay_worker.sig_log.connect(write_log)
        self.overlay_worker.sig_finished.connect(self._on_overlay_finished)
        self.overlay_worker.sig_error.connect(self._on_overlay_error)
        self.overlay_worker.start()

    def _stop_overlay(self):
        if self.overlay_worker:
            self.status_badge.setText("Deteniendo...")
            self.status_badge.setStyleSheet("background-color: #F59E0B; color: white;")
            self.overlay_worker.stop()
            self.btn_stop_overlay.setEnabled(False)

    def _on_board_detected(self, region: tuple, board_size: int):
        if self.overlay and self.overlay_worker and self.overlay_worker.capturer:
            self.overlay.set_scale(self.overlay_worker.capturer.scale)
            self.overlay.set_board_region(region, board_size=board_size)

    def _on_overlay_suggest(self, move: Move, board_size: int, white_at_bottom: bool, region: tuple, res: SearchResult):
        scale = (
            self.overlay_worker.capturer.scale
            if (self.overlay_worker and self.overlay_worker.capturer)
            else 1.0
        )
        if self.overlay:
            self.overlay.set_suggestion(move, board_size, white_at_bottom, region, scale, res.score_text)
        if self.cb_sound.isChecked():
            try:
                QApplication.beep()
            except Exception:
                pass
        self.lbl_overlay_move.setText(
            f"🎯 Sugerencia: {move.to_algebraic(board_size)}   (Eval {res.score_text} • prof {res.depth})"
        )
        self.lbl_overlay_move.setStyleSheet("color: #38BDF8; font-weight: bold; font-size: 18px;")

    def _on_overlay_clear(self):
        if self.overlay:
            self.overlay.clear_suggestion()
        self.lbl_overlay_move.setText("⏳ Esperando jugada del rival...")
        self.lbl_overlay_move.setStyleSheet("color: #94A3B8; font-weight: normal; font-size: 15px;")

    def _on_overlay_finished(self, msg: str):
        self.btn_start_overlay.setEnabled(True)
        self.btn_stop_overlay.setEnabled(False)
        self.status_badge.setText("Listo")
        self.status_badge.setStyleSheet("background-color: #64748B; color: white;")
        if self.overlay:
            self.overlay.clear_suggestion()
            self.overlay.set_board_region(None)
        write_log(f"--- {msg} ---")

    def _on_overlay_error(self, err: str):
        self._on_overlay_finished("Error")
        self.status_badge.setText("Error")
        self.status_badge.setStyleSheet("background-color: #EF4444; color: white;")
        QMessageBox.critical(self, "Error del Asistente", err)

    # ------------------------------------------------------------------ #
    # Hotkeys y cierre seguro
    # ------------------------------------------------------------------ #
    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key.Key_F6:
            if self.overlay:
                if self.overlay.isVisible():
                    self.overlay.hide()
                    self.statusBar().showMessage("Overlay oculto (F6 para mostrar)", 3000)
                else:
                    self.overlay.show()
                    self.statusBar().showMessage("Overlay visible", 3000)
        elif key == Qt.Key.Key_F7:
            if self.overlay_worker and self.overlay_worker.isRunning() and self.overlay_worker.session:
                self.statusBar().showMessage("Forzando re-sincronización del tablero...", 3000)
                self.overlay_worker.session.request_resync()
        elif key == Qt.Key.Key_F8:
            if self.overlay_worker and self.overlay_worker.isRunning():
                self._stop_overlay()
            else:
                self._start_overlay()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        self._cancel_ai_think()
        if self.overlay_worker and self.overlay_worker.isRunning():
            self.overlay_worker.stop()
            self.overlay_worker.wait(3000)
        if self.overlay:
            self.overlay.close()
        event.accept()

    def _apply_styles(self):
        self.setStyleSheet("""
            QMainWindow, #CentralWidget, QScrollArea { background-color: #0F172A; }
            QWidget { color: #F8FAFC; font-family: 'Segoe UI', system-ui, sans-serif; font-size: 13px; }
            #HeaderFrame {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #1E293B, stop:1 #334155);
                border-radius: 8px; border: 1px solid #475569;
            }
            #MainTitle { font-size: 18px; font-weight: bold; color: #38BDF8; }
            #Subtitle { font-size: 12px; color: #94A3B8; }
            #StatusBadge {
                background-color: #64748B; color: white; font-weight: bold;
                padding: 6px 14px; border-radius: 12px; font-size: 12px;
            }
            QGroupBox {
                border: 1px solid #334155; border-radius: 8px;
                margin-top: 12px; padding-top: 12px; font-weight: bold; color: #E2E8F0;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; }
            QTabWidget::pane {
                border: 1px solid #334155; border-radius: 8px;
                background-color: #1E293B; padding: 8px;
            }
            QTabBar::tab {
                background-color: #0F172A; color: #94A3B8; padding: 8px 16px;
                border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 4px;
            }
            QTabBar::tab:selected { background-color: #1E293B; color: #38BDF8; font-weight: bold; }
            QComboBox, QSpinBox, QDoubleSpinBox {
                background-color: #0F172A; border: 1px solid #475569;
                border-radius: 6px; padding: 5px 8px; color: #F8FAFC;
            }
            QPushButton {
                background-color: #334155; border: 1px solid #475569;
                border-radius: 6px; padding: 7px 14px; font-weight: bold; color: white;
            }
            QPushButton:hover { background-color: #475569; }
            #StartButton {
                background-color: #059669; border: 1px solid #10B981; font-size: 14px; padding: 9px;
            }
            #StartButton:hover { background-color: #10B981; }
            #StartButton:disabled { background-color: #1E293B; border-color: #334155; color: #64748B; }
            #StopButton {
                background-color: #DC2626; border: 1px solid #EF4444; font-size: 14px; padding: 9px;
            }
            #StopButton:hover { background-color: #EF4444; }
            #StopButton:disabled { background-color: #1E293B; border-color: #334155; color: #64748B; }
            #InfoFrame {
                background-color: #0F172A; border: 1px solid #334155;
                border-radius: 6px; padding: 8px 12px;
            }
            #MoveSuggestion { font-size: 16px; font-weight: bold; color: #10B981; }
            #FenLabel { font-size: 11px; color: #94A3B8; font-family: 'Consolas', monospace; }
            #LogConsole {
                background-color: #020617; border: 1px solid #1E293B;
                border-radius: 6px; font-family: 'Consolas', monospace; font-size: 12px; color: #CBD5E1;
            }
            QProgressBar {
                border: 1px solid #334155; border-radius: 6px; text-align: center;
                background-color: #1E293B; color: #F8FAFC; font-weight: bold; height: 22px;
            }
            QProgressBar::chunk { background-color: #0EA5E9; border-radius: 5px; }
        """)


def _install_crash_handlers() -> None:
    import faulthandler

    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        fh = open(LOG_DIR / "crash_nativo.log", "a", encoding="utf-8")
        faulthandler.enable(fh)
        globals()["_crash_fh"] = fh
    except Exception:
        pass

    def hook(exc_type, exc, tb):
        write_log("Excepción no controlada:\n" + "".join(traceback.format_exception(exc_type, exc, tb)))

    sys.excepthook = hook
    threading.excepthook = lambda args: hook(args.exc_type, args.exc_value, args.exc_traceback)


def run_gui() -> None:
    _install_crash_handlers()
    write_log("===== Checkers Assistant iniciado =====")
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("CheckersAssistant.App")
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    for name in ("icon.ico", "icon.png"):
        icon_path = get_base_path() / "assets" / name
        if icon_path.is_file():
            app.setWindowIcon(QIcon(str(icon_path)))
            break
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
