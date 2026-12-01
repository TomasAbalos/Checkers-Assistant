"""Sesión de seguimiento de partida en pantalla para el Modo Asistente / Overlay."""

from __future__ import annotations

import time
from typing import Callable, Optional

import cv2

from .capture.base import Region
from .engine.ai import CheckersAI, SearchResult
from .rules import BLACK, WHITE, CheckersBoard, Move, infer_white_at_bottom
from .vision import board_detect, move_detect
from .vision.recognizer import CheckersRecognizer


class BoardNotFound(RuntimeError):
    pass


class CheckersSession:
    """Detecta el tablero en pantalla, rastrea jugadas y sugiere la mejor respuesta en overlay."""

    RECOGNIZER_CHECK_INTERVAL = 180

    def __init__(
        self,
        capturer,
        ai: CheckersAI,
        recognizer: CheckersRecognizer,
        *,
        variant: str = "american",
        depth_mode: bool = False,
        depth: int = 8,
        move_time: float = 0.50,
        difficulty: int = 4,
        white_at_bottom: Optional[bool] = None,
        initial_turn: str = "my_turn",  # 'my_turn', 'opponent_turn', 'white', 'black'
        manual_region: Optional[Region] = None,
        confidence_floor: float = 0.60,
        log: Callable = print,
        on_board_detected: Optional[Callable] = None,
        on_suggest_move: Optional[Callable] = None,
        on_clear_suggestion: Optional[Callable] = None,
        on_position_update: Optional[Callable] = None,
    ):
        self.capturer = capturer
        self.ai = ai
        self.recognizer = recognizer
        self.variant = variant
        self.depth_mode = depth_mode
        self.depth = depth
        self.move_time = move_time
        self.difficulty = difficulty
        self._white_at_bottom_override = white_at_bottom
        self.white_at_bottom = True if white_at_bottom is None else white_at_bottom
        self.initial_turn = initial_turn
        self.region: Optional[Region] = manual_region
        self.confidence_floor = confidence_floor
        self.log = log
        self.on_board_detected = on_board_detected
        self.on_suggest_move = on_suggest_move
        self.on_clear_suggestion = on_clear_suggestion
        self.on_position_update = on_position_update

        self._stopped = False
        self._force_resync = False
        self._last_board: Optional[CheckersBoard] = None

    def stop(self) -> None:
        self._stopped = True
        self.ai.stop()

    def request_resync(self) -> None:
        self._force_resync = True

    def locate(self, attempts: int = 30, wait: float = 0.8) -> Optional[Region]:
        from .rules import get_variant

        size = get_variant(self.variant).size
        if self.region is not None:
            if self.on_board_detected:
                self.on_board_detected(self.region)
            return self.region

        for _ in range(attempts):
            if self._stopped:
                return None
            region = board_detect.locate_board(self.capturer.grab(), board_size=size)
            if region is not None:
                self.region = region
                if self.on_board_detected:
                    self.on_board_detected(region)
                return region
            self.log(f"Tablero {size}×{size} no encontrado en pantalla, reintentando...")
            time.sleep(wait)

        if self._stopped:
            return None
        raise BoardNotFound(
            f"No se pudo encontrar un tablero de damas {size}×{size} en pantalla. "
            "Asegúrate de que esté completamente visible."
        )

    def read_position(self) -> tuple[CheckersBoard, bool]:
        from .rules import get_variant

        spec = get_variant(self.variant)
        img = self.capturer.grab(self.region)
        grid, conf = self.recognizer.classify_squares(img, size=spec.size)
        parity = self.recognizer.last_dark_parity

        if self._white_at_bottom_override is not None:
            white_at_bottom = self._white_at_bottom_override
        elif self._last_board is not None:
            white_at_bottom = self.white_at_bottom
        else:
            white_at_bottom = infer_white_at_bottom(grid)

        our_color = WHITE if white_at_bottom else BLACK
        if self.initial_turn == "my_turn":
            turn = our_color
        elif self.initial_turn == "opponent_turn":
            turn = -our_color
        elif self.initial_turn == "white":
            turn = WHITE
        elif self.initial_turn == "black":
            turn = BLACK
        else:
            turn = WHITE

        # Si el tablero está invertido (white_at_bottom=False), la paridad en coords canónicas
        # coincide con la de pantalla porque (N-1-r + N-1-c) % 2 == (r + c) % 2 para N par.
        board = CheckersBoard.from_grid(
            grid,
            spec,
            white_at_bottom=white_at_bottom,
            turn=turn,
            dark_parity=parity,
        )
        min_conf = float(conf.min())
        if min_conf < self.confidence_floor:
            self.log(f"Aviso: confianza mínima de lectura {min_conf:.2f} (umbral {self.confidence_floor:.2f}).")
        return board, white_at_bottom

    def run(self) -> None:
        if self.region is None:
            self.locate()
        if self._stopped or self.region is None:
            return
        if self.on_board_detected:
            self.on_board_detected(self.region)
        self.log(f"Región del tablero: {self.region}")

        board, self.white_at_bottom = self.read_position()
        if self._last_board is not None:
            board = self._adopt_resync(self._last_board, board, force=True)

        our_color = WHITE if self.white_at_bottom else BLACK
        side_name = "Blancas/Claras" if our_color == WHITE else "Negras/Oscuras"
        self.log(f"Jugando {side_name} ({board.spec.name}) | {board.to_compact_str()}")
        if self.on_position_update:
            self.on_position_update(board, self.white_at_bottom)

        old_gray = self._grab_gray()
        while not board.is_game_over() and not self._stopped:
            self._last_board = board
            if board.turn == our_color:
                result = self._choose_move(board)
                if self._stopped:
                    break
                if result.move is None:
                    time.sleep(0.4)
                    board = self._adopt_resync(board, self._safe_resync(board), force=True)
                    old_gray = self._grab_gray()
                    if self.on_position_update:
                        self.on_position_update(board, self.white_at_bottom)
                    continue
                self.log(
                    f"Sugerencia: {result.move.to_algebraic(board.size)} "
                    f"(eval {result.score_text}, prof {result.depth}, {result.elapsed:.2f}s)"
                )
                if self.on_suggest_move:
                    self.on_suggest_move(result.move, self.white_at_bottom, self.region, result)

            ev = self._await_move(board, old_gray)
            if board.turn == our_color and self.on_clear_suggestion:
                self.on_clear_suggestion()
            if self._stopped or ev[0] == "stop":
                break
            if ev[0] == "resync":
                board = self._adopt_resync(board, ev[1], force=ev[2])
                old_gray = self._grab_gray()
                self.log(f"Posición re-sincronizada: {board.to_compact_str()}")
                if self.on_position_update:
                    self.on_position_update(board, self.white_at_bottom)
                continue

            played_move, old_gray = ev[1], ev[2]
            mover = "Nosotros" if board.turn == our_color else "Rival"
            board.push(played_move)
            self.log(f"{mover} jugó {played_move.to_algebraic(board.size)}")
            if self.on_position_update:
                self.on_position_update(board, self.white_at_bottom)

        if not self._stopped:
            self.log(f"Fin de partida: {board.result_text()}")

    def _grab_gray(self):
        return cv2.cvtColor(self.capturer.grab(self.region), cv2.COLOR_BGR2GRAY)

    def _choose_move(self, board: CheckersBoard) -> SearchResult:
        if self.depth_mode:
            return self.ai.best_move(board, depth=self.depth, difficulty=self.difficulty)
        return self.ai.best_move(board, move_time=self.move_time, difficulty=self.difficulty)

    def _safe_resync(self, board: CheckersBoard) -> Optional[CheckersBoard]:
        try:
            return self._resync(board)
        except Exception as exc:
            self.log(f"Re-sync fallido: {exc}")
            return None

    def _resync(self, current: CheckersBoard, attempts: int = 12, wait: float = 0.25) -> CheckersBoard:
        last_grid = None
        for _ in range(attempts):
            if self._stopped:
                raise RuntimeError("sesión detenida")
            img = self.capturer.grab(self.region)
            grid, conf = self.recognizer.classify_squares(
                img, size=current.size, dark_parity=current.dark_parity
            )
            if float(conf.min()) >= self.confidence_floor:
                if grid == last_grid:
                    return CheckersBoard.from_grid(
                        grid,
                        current.spec,
                        white_at_bottom=self.white_at_bottom,
                        turn=current.turn,
                        dark_parity=current.dark_parity,
                    )
                last_grid = grid
                time.sleep(0.12)
                continue
            last_grid = None
            time.sleep(wait)
        # Fallback: última lectura válida
        img = self.capturer.grab(self.region)
        grid, _ = self.recognizer.classify_squares(
            img, size=current.size, dark_parity=current.dark_parity
        )
        return CheckersBoard.from_grid(
            grid,
            current.spec,
            white_at_bottom=self.white_at_bottom,
            turn=current.turn,
            dark_parity=current.dark_parity,
        )

    def _adopt_resync(
        self,
        current: CheckersBoard,
        resynced: Optional[CheckersBoard],
        force: bool = False,
    ) -> CheckersBoard:
        if resynced is None:
            return current
        obs_grid = resynced.to_grid(self.white_at_bottom)
        if obs_grid == current.to_grid(self.white_at_bottom):
            return current

        # 1. Explicable con 1 jugada legal
        m1_list = move_detect.match_move_from_grid(current, obs_grid, self.white_at_bottom)
        if len(m1_list) == 1:
            nxt = current.copy()
            nxt.push(m1_list[0])
            self.log(f"Re-sync: jugada detectada {m1_list[0].to_algebraic(current.size)}")
            return nxt

        # 2. Explicable con 2 jugadas legales (nuestra + rival)
        m2_list = move_detect.match_two_ply_from_grid(current, obs_grid, self.white_at_bottom)
        if len(m2_list) == 1:
            nxt = current.copy()
            nxt.push(m2_list[0][0])
            nxt.push(m2_list[0][1])
            self.log(
                f"Re-sync: 2 jugadas detectadas "
                f"{m2_list[0][0].to_algebraic(current.size)}, {m2_list[0][1].to_algebraic(current.size)}"
            )
            return nxt

        # 3. Diferencia pequeña sin jugada legal -> probable error visual pasajero
        diff = sum(1 for a, b in zip(current.cells, resynced.cells) if a != b)
        if diff <= 2 and not force:
            self.log(f"Re-sync ignorado: {diff} casilla(s) distintas sin jugada legal.")
            return current

        return resynced

    def _await_move(self, board: CheckersBoard, old_gray):
        checks = 0
        while not self._stopped:
            time.sleep(0.015)
            if self._force_resync:
                self._force_resync = False
                return ("resync", self._safe_resync(board), True)
            new_gray = self._grab_gray()
            if move_detect.board_changed(old_gray, new_gray, board.size):
                break
            checks += 1
            if checks >= self.RECOGNIZER_CHECK_INTERVAL:
                checks = 0
                img = self.capturer.grab(self.region)
                grid, conf = self.recognizer.classify_squares(
                    img, size=board.size, dark_parity=board.dark_parity
                )
                if float(conf.min()) >= self.confidence_floor and grid != board.to_grid(self.white_at_bottom):
                    return ("resync", self._safe_resync(board), False)

        if self._stopped:
            return ("stop", None, None)

        # Esperar a que termine la animación de movimiento / salto múltiple
        stable_frames = 0
        last_gray = new_gray
        while not self._stopped:
            time.sleep(0.03)
            cur_gray = self._grab_gray()
            if move_detect.board_changed(last_gray, cur_gray, board.size):
                last_gray = cur_gray
                stable_frames = 0
                continue

            stable_frames += 1
            if stable_frames < 3:
                continue

            img = self.capturer.grab(self.region)
            grid, _ = self.recognizer.classify_squares(
                img, size=board.size, dark_parity=board.dark_parity
            )
            matches = move_detect.match_move_from_grid(board, grid, self.white_at_bottom)
            if len(matches) == 1:
                return ("move", matches[0], cur_gray)
            if stable_frames > 25:
                return ("resync", self._safe_resync(board), False)

        return ("stop", None, None)
