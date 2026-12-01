"""Motor de IA integrado para Damas multi-variante.

Usa Negamax con poda Alpha-Beta, búsqueda de quiescencia en capturas,
tabla de transposición con Zobrist hashing, ordenamiento de jugadas
e Iterative Deepening con límite de tiempo o profundidad fija.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ..rules import (
    BLACK,
    BLACK_KING,
    BLACK_MAN,
    EMPTY,
    WHITE,
    WHITE_KING,
    WHITE_MAN,
    CheckersBoard,
    Move,
    is_king,
)

INF = 100_000
WIN_SCORE = 50_000

TT_EXACT = 0
TT_LOWER = 1
TT_UPPER = 2

DIFFICULTY_PRESETS: Dict[int, dict] = {
    1: {"name": "🌱 Principiante", "max_depth": 2, "noise_cp": 45, "default_time": 0.10},
    2: {"name": "🥉 Casual", "max_depth": 3, "noise_cp": 18, "default_time": 0.20},
    3: {"name": "🥈 Jugador de Club", "max_depth": 5, "noise_cp": 0, "default_time": 0.40},
    4: {"name": "🥇 Maestro", "max_depth": 7, "noise_cp": 0, "default_time": 0.80},
    5: {"name": "🏆 Gran Maestro", "max_depth": 11, "noise_cp": 0, "default_time": 1.50},
}

_PIECE_INDEX = {
    WHITE_MAN: 0,
    WHITE_KING: 1,
    BLACK_MAN: 2,
    BLACK_KING: 3,
}


class _SearchTimeout(Exception):
    pass


@dataclass
class SearchResult:
    move: Optional[Move]
    score_cp: int
    score_text: str
    depth: int
    nodes: int
    elapsed: float
    top_moves: List[Move]


class CheckersAI:
    """Motor autónomo para cualquier variante de CheckersBoard (8×8 o 10×10)."""

    MAX_TT_ENTRIES = 200_000

    def __init__(self, difficulty: int = 4, seed: Optional[int] = None):
        self.difficulty = max(1, min(5, int(difficulty)))
        self._rng = random.Random(seed)
        self._zobrist_tables: Dict[int, Tuple[List[List[int]], int]] = {}
        self._tt: Dict[int, Tuple[int, int, int, Optional[Move]]] = {}
        self._nodes = 0
        self._deadline = 0.0
        self._stop_flag = False

    def stop(self) -> None:
        self._stop_flag = True

    def clear_cache(self) -> None:
        self._tt.clear()

    def _get_zobrist(self, size: int) -> Tuple[List[List[int]], int]:
        if size not in self._zobrist_tables:
            rng = random.Random(0xC4EC4E25 + size)
            table = [[rng.getrandbits(64) for _ in range(4)] for _ in range(size * size)]
            side_key = rng.getrandbits(64)
            self._zobrist_tables[size] = (table, side_key)
        return self._zobrist_tables[size]

    def _hash_board(self, board: CheckersBoard) -> int:
        table, side_key = self._get_zobrist(board.size)
        h = 0 if board.turn == WHITE else side_key
        for idx, p in enumerate(board.cells):
            if p != EMPTY:
                h ^= table[idx][_PIECE_INDEX[p]]
        return h

    # ------------------------------------------------------------------ #
    # Evaluación posicional
    # ------------------------------------------------------------------ #
    def evaluate(self, board: CheckersBoard) -> int:
        """Evaluación estática en centipeones (100 = 1 ficha) desde board.turn."""
        n = board.size
        cells = board.cells
        king_val = board.spec.king_value
        mid = (n - 1) / 2.0

        w_score = 0
        b_score = 0
        w_men = w_kings = b_men = b_kings = 0
        w_positions: List[Tuple[int, int, bool]] = []
        b_positions: List[Tuple[int, int, bool]] = []

        for idx, p in enumerate(cells):
            if p == EMPTY:
                continue
            r, c = divmod(idx, n)
            center_c = int((mid - abs(c - mid)) * 4)
            center_r = int((mid - abs(r - mid)) * 3)

            if p == WHITE_MAN:
                w_men += 1
                adv = (n - 1 - r)
                val = 100 + adv * 4 + center_c
                if r == n - 1:
                    val += 14  # guardia de fila trasera
                elif adv == n - 2:
                    val += 18  # a un paso de coronar
                w_score += val
                w_positions.append((r, c, False))
            elif p == WHITE_KING:
                w_kings += 1
                val = king_val + center_c + center_r
                if r == 0 or r == n - 1 or c == 0 or c == n - 1:
                    val -= 10
                w_score += val
                w_positions.append((r, c, True))
            elif p == BLACK_MAN:
                b_men += 1
                adv = r
                val = 100 + adv * 4 + center_c
                if r == 0:
                    val += 14
                elif adv == n - 2:
                    val += 18
                b_score += val
                b_positions.append((r, c, False))
            elif p == BLACK_KING:
                b_kings += 1
                val = king_val + center_c + center_r
                if r == 0 or r == n - 1 or c == 0 or c == n - 1:
                    val -= 10
                b_score += val
                b_positions.append((r, c, True))

        total = w_men + w_kings + b_men + b_kings
        if w_men + w_kings == 0:
            diff = -WIN_SCORE
        elif b_men + b_kings == 0:
            diff = WIN_SCORE
        else:
            # En finales con ventaja, acercar nuestras damas a las fichas rivales
            # y empujar al rival hacia los bordes para forzar victoria.
            if total <= 8 and w_score != b_score:
                if w_score > b_score and w_kings > 0:
                    dist_sum = 0
                    for wr, wc, wk in w_positions:
                        if wk:
                            min_d = min(max(abs(wr - br), abs(wc - bc)) for br, bc, _ in b_positions)
                            dist_sum += min_d
                    w_score += max(0, (n * w_kings - dist_sum) * 5)
                elif b_score > w_score and b_kings > 0:
                    dist_sum = 0
                    for br, bc, bk in b_positions:
                        if bk:
                            min_d = min(max(abs(br - wr), abs(bc - wc)) for wr, wc, _ in w_positions)
                            dist_sum += min_d
                    b_score += max(0, (n * b_kings - dist_sum) * 5)

            diff = w_score - b_score

        return diff if board.turn == WHITE else -diff

    # ------------------------------------------------------------------ #
    # Ordenamiento y búsqueda
    # ------------------------------------------------------------------ #
    def _order_moves(
        self,
        board: CheckersBoard,
        moves: List[Move],
        tt_move: Optional[Move],
    ) -> List[Move]:
        n = board.size
        mid = (n - 1) / 2.0

        def key(m: Move) -> int:
            if tt_move is not None and m == tt_move:
                return 1_000_000
            score = 0
            if m.is_capture:
                score += 50_000 + len(m.captured) * 1000
                for r, c in m.captured:
                    if is_king(board.cells[r * n + c]):
                        score += 600
            if m.promotes:
                score += 10_000
            er, ec = m.end
            score += int((mid - abs(ec - mid)) * 20)
            return score

        return sorted(moves, key=key, reverse=True)

    def _check_time(self) -> None:
        if self._stop_flag:
            raise _SearchTimeout()
        if (self._nodes & 1023) == 0 and self._deadline > 0.0 and time.perf_counter() >= self._deadline:
            raise _SearchTimeout()

    def _quiesce(self, board: CheckersBoard, alpha: int, beta: int, qdepth: int) -> int:
        self._nodes += 1
        self._check_time()

        if board.is_draw():
            return 0

        captures = board._generate_captures(board.turn)
        if not captures or qdepth <= 0:
            return self.evaluate(board)

        # En damas con captura obligatoria, la posición no es quieta:
        # debemos respetar las reglas de mayoría/calidad y buscar las capturas.
        if board.spec.majority_capture:
            max_len = max(len(m.captured) for m in captures)
            captures = [m for m in captures if len(m.captured) == max_len]
        if board.spec.quality_capture:
            max_k = max(
                sum(1 for r, c in m.captured if is_king(board.cells[r * board.size + c]))
                for m in captures
            )
            captures = [
                m
                for m in captures
                if sum(1 for r, c in m.captured if is_king(board.cells[r * board.size + c])) == max_k
            ]

        best = -INF
        for m in self._order_moves(board, captures, None):
            board.push(m)
            val = -self._quiesce(board, -beta, -alpha, qdepth - 1)
            board.pop()
            if val > best:
                best = val
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break
        return best

    def _negamax(self, board: CheckersBoard, depth: int, alpha: int, beta: int, ply: int) -> int:
        self._nodes += 1
        self._check_time()

        if ply > 0 and board.is_draw():
            return 0

        key = self._hash_board(board)
        alpha_orig = alpha
        tt_move: Optional[Move] = None

        entry = self._tt.get(key)
        if entry is not None:
            e_depth, e_flag, e_val, e_move = entry
            tt_move = e_move
            if e_depth >= depth:
                if e_flag == TT_EXACT:
                    return e_val
                elif e_flag == TT_LOWER:
                    alpha = max(alpha, e_val)
                elif e_flag == TT_UPPER:
                    beta = min(beta, e_val)
                if alpha >= beta:
                    return e_val

        moves = board.legal_moves()
        if not moves:
            return -(WIN_SCORE - ply)

        if depth <= 0:
            return self._quiesce(board, alpha, beta, 8)

        # Extensión de 1 ply cuando hay una sola jugada forzada (muy común en capturas)
        ext = 1 if len(moves) == 1 and ply < 16 else 0

        ordered = self._order_moves(board, moves, tt_move)
        best_val = -INF
        best_move = ordered[0]

        for m in ordered:
            board.push(m)
            val = -self._negamax(board, depth - 1 + ext, -beta, -alpha, ply + 1)
            board.pop()
            if val > best_val:
                best_val = val
                best_move = m
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break

        if len(self._tt) >= self.MAX_TT_ENTRIES:
            self._tt.clear()
        if best_val <= alpha_orig:
            flag = TT_UPPER
        elif best_val >= beta:
            flag = TT_LOWER
        else:
            flag = TT_EXACT
        self._tt[key] = (depth, flag, best_val, best_move)
        return best_val

    # ------------------------------------------------------------------ #
    # API principal
    # ------------------------------------------------------------------ #
    def best_move(
        self,
        board: CheckersBoard,
        *,
        depth: Optional[int] = None,
        move_time: Optional[float] = None,
        difficulty: Optional[int] = None,
    ) -> SearchResult:
        """Calcula la mejor jugada respetando profundidad, tiempo y dificultad."""
        t0 = time.perf_counter()
        self._nodes = 0
        self._stop_flag = False

        diff = self.difficulty if difficulty is None else max(1, min(5, int(difficulty)))
        preset = DIFFICULTY_PRESETS[diff]
        target_depth = depth if depth is not None else preset["max_depth"]
        noise_cp = preset["noise_cp"] if depth is None else 0

        if move_time is not None and move_time > 0:
            self._deadline = t0 + move_time
        elif depth is None:
            self._deadline = t0 + preset["default_time"]
        else:
            self._deadline = 0.0

        work = board.copy()
        moves = work.legal_moves()
        if not moves:
            return SearchResult(None, -WIN_SCORE, "Sin jugadas", 0, 0, 0.0, [])

        if len(moves) == 1:
            work.push(moves[0])
            sc = -self.evaluate(work)
            return SearchResult(
                move=moves[0],
                score_cp=sc,
                score_text=self._format_score(sc, board.turn),
                depth=1,
                nodes=1,
                elapsed=time.perf_counter() - t0,
                top_moves=[moves[0]],
            )

        best_move = moves[0]
        best_score = 0
        completed_depth = 0
        scored_root: List[Tuple[int, Move]] = [(0, m) for m in moves]

        for d in range(1, target_depth + 1):
            try:
                cur_scores: List[Tuple[int, Move]] = []
                alpha = -INF
                beta = INF
                ordered = self._order_moves(work, moves, best_move)
                d_best_val = -INF
                d_best_move = ordered[0]

                for idx, m in enumerate(ordered):
                    work.push(m)
                    if idx == 0:
                        val = -self._negamax(work, d - 1, -beta, -alpha, 1)
                    else:
                        # Ventana nula (PVS) para acelerar en nodos no principales
                        val = -self._negamax(work, d - 1, -alpha - 1, -alpha, 1)
                        if alpha < val < beta:
                            val = -self._negamax(work, d - 1, -beta, -alpha, 1)
                    work.pop()

                    cur_scores.append((val, m))
                    if val > d_best_val:
                        d_best_val = val
                        d_best_move = m
                    if val > alpha:
                        alpha = val

                best_move = d_best_move
                best_score = d_best_val
                completed_depth = d
                cur_scores.sort(key=lambda item: item[0], reverse=True)
                scored_root = cur_scores

                # Si ya encontramos victoria forzada, no hace falta seguir profundizando
                if abs(best_score) >= WIN_SCORE - 100:
                    break
            except _SearchTimeout:
                break

        # Aplicar leve variedad humana en niveles bajos (Principiante / Casual)
        if noise_cp > 0 and len(scored_root) > 1:
            noisy = [(sc + self._rng.randint(-noise_cp, noise_cp), m) for sc, m in scored_root]
            noisy.sort(key=lambda item: item[0], reverse=True)
            best_move = noisy[0][1]
            best_score = next(sc for sc, m in scored_root if m == best_move)

        top_moves = [m for _, m in scored_root[:3]]
        elapsed = time.perf_counter() - t0
        return SearchResult(
            move=best_move,
            score_cp=best_score,
            score_text=self._format_score(best_score, board.turn),
            depth=completed_depth,
            nodes=self._nodes,
            elapsed=elapsed,
            top_moves=top_moves,
        )

    @staticmethod
    def _format_score(score_cp: int, turn: int) -> str:
        """Devuelve texto de ventaja desde la perspectiva de las Blancas (+ = Blancas mejor)."""
        white_cp = score_cp if turn == WHITE else -score_cp
        if abs(white_cp) >= WIN_SCORE - 500:
            return "+Victoria" if white_cp > 0 else "-Victoria"
        val = white_cp / 100.0
        if abs(val) < 0.05:
            return "0.0"
        return f"{val:+.1f}"
