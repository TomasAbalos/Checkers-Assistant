"""Motor de reglas completo para Damas multi-variante.

Variantes soportadas:
  - american      : Damas Americanas / Inglesas (8x8, 12 fichas, rey 1 casilla, peón come adelante)
  - spanish       : Damas Españolas (8x8, 12 fichas, rey volador, peón come adelante, mayoría + calidad)
  - brazilian     : Damas Brasileñas (8x8, 12 fichas, rey volador, peón come atrás/adelante, mayoría)
  - international : Damas Internacionales (10x10, 20 fichas, rey volador, peón come atrás/adelante, mayoría)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

EMPTY = 0
WHITE_MAN = 1
WHITE_KING = 2
BLACK_MAN = -1
BLACK_KING = -2

WHITE = 1
BLACK = -1

PIECE_LABELS = {
    EMPTY: "empty",
    WHITE_MAN: "wM",
    WHITE_KING: "wK",
    BLACK_MAN: "bM",
    BLACK_KING: "bK",
}
LABEL_TO_PIECE = {v: k for k, v in PIECE_LABELS.items()}

DIAGONALS = ((-1, -1), (-1, 1), (1, -1), (1, 1))


@dataclass(frozen=True)
class VariantSpec:
    id: str
    name: str
    size: int
    start_rows: int
    dark_parity: int  # (r + c) % 2 == dark_parity son casillas jugables
    flying_kings: bool
    men_capture_backwards: bool
    mandatory_capture: bool
    majority_capture: bool  # capturar la mayor cantidad posible de fichas
    quality_capture: bool  # a igual cantidad, capturar la mayor cantidad de damas/reyes
    promote_mid_jump_stops: bool  # True: al llegar a corona termina el turno y corona
    king_value: int  # valor relativo para el motor de IA


VARIANTS: Dict[str, VariantSpec] = {
    "american": VariantSpec(
        id="american",
        name="Damas Americanas / Inglesas (8×8)",
        size=8,
        start_rows=3,
        dark_parity=1,
        flying_kings=False,
        men_capture_backwards=False,
        mandatory_capture=True,
        majority_capture=False,
        quality_capture=False,
        promote_mid_jump_stops=True,
        king_value=300,
    ),
    "spanish": VariantSpec(
        id="spanish",
        name="Damas Españolas (8×8)",
        size=8,
        start_rows=3,
        dark_parity=0,  # casilla inferior derecha oscura en tablero español tradicional
        flying_kings=True,
        men_capture_backwards=False,
        mandatory_capture=True,
        majority_capture=True,
        quality_capture=True,
        promote_mid_jump_stops=True,
        king_value=450,
    ),
    "brazilian": VariantSpec(
        id="brazilian",
        name="Damas Brasileñas (8×8)",
        size=8,
        start_rows=3,
        dark_parity=1,
        flying_kings=True,
        men_capture_backwards=True,
        mandatory_capture=True,
        majority_capture=True,
        quality_capture=False,
        promote_mid_jump_stops=False,
        king_value=450,
    ),
    "international": VariantSpec(
        id="international",
        name="Damas Internacionales (10×10)",
        size=10,
        start_rows=4,
        dark_parity=1,
        flying_kings=True,
        men_capture_backwards=True,
        mandatory_capture=True,
        majority_capture=True,
        quality_capture=False,
        promote_mid_jump_stops=False,
        king_value=480,
    ),
}


def get_variant(name: str) -> VariantSpec:
    key = name.strip().lower()
    if key not in VARIANTS:
        raise ValueError(f"Variante desconocida: {name!r}. Opciones: {', '.join(VARIANTS)}")
    return VARIANTS[key]


def is_white(piece: int) -> bool:
    return piece > 0


def is_black(piece: int) -> bool:
    return piece < 0


def is_king(piece: int) -> bool:
    return piece == WHITE_KING or piece == BLACK_KING


def piece_color(piece: int) -> int:
    if piece > 0:
        return WHITE
    if piece < 0:
        return BLACK
    return 0


def coord_to_algebraic(row: int, col: int, size: int) -> str:
    """Convierte (row, col) canónico (row 0 = arriba) a notación tipo 'a3', 'j10'."""
    return f"{chr(ord('a') + col)}{size - row}"


def coord_to_pdn_number(row: int, col: int, size: int, dark_parity: int) -> Optional[int]:
    """Número estándar PDN (1..32 en 8×8, 1..50 en 10×10) de una casilla jugable."""
    if (row + col) % 2 != dark_parity:
        return None
    per_row = size // 2
    idx_in_row = col // 2
    return row * per_row + idx_in_row + 1


@dataclass(frozen=True)
class Move:
    """Jugada completa (simple o captura simple/múltiple)."""

    path: Tuple[Tuple[int, int], ...]
    captured: Tuple[Tuple[int, int], ...] = ()
    promotes: bool = False

    @property
    def start(self) -> Tuple[int, int]:
        return self.path[0]

    @property
    def end(self) -> Tuple[int, int]:
        return self.path[-1]

    @property
    def is_capture(self) -> bool:
        return len(self.captured) > 0

    def to_algebraic(self, size: int) -> str:
        sep = "×" if self.is_capture else "-"
        text = sep.join(coord_to_algebraic(r, c, size) for r, c in self.path)
        return f"{text}★" if self.promotes else text

    def to_pdn(self, size: int, dark_parity: int) -> str:
        sep = "x" if self.is_capture else "-"
        nums = []
        for r, c in self.path:
            n = coord_to_pdn_number(r, c, size, dark_parity)
            nums.append(str(n) if n is not None else coord_to_algebraic(r, c, size))
        return sep.join(nums)


@dataclass
class _UndoRecord:
    move: Move
    moved_piece: int
    captured_pieces: Tuple[int, ...]
    prev_no_progress: int
    prev_turn: int


class CheckersBoard:
    """Estado mutable del tablero de damas con soporte para las 4 variantes."""

    def __init__(
        self,
        variant: str | VariantSpec = "american",
        *,
        dark_parity: Optional[int] = None,
        empty: bool = False,
        turn: int = WHITE,
    ):
        self.spec: VariantSpec = get_variant(variant) if isinstance(variant, str) else variant
        self.size: int = self.spec.size
        self.dark_parity: int = self.spec.dark_parity if dark_parity is None else (dark_parity % 2)
        self.turn: int = turn
        self.no_progress_ply: int = 0
        self.cells: List[int] = [EMPTY] * (self.size * self.size)
        self._history: List[_UndoRecord] = []
        self._position_counts: Dict[Tuple[int, Tuple[int, ...]], int] = {}

        if not empty:
            self.reset()
        else:
            self._record_position()

    def reset(self, turn: int = WHITE) -> None:
        n = self.size
        self.cells = [EMPTY] * (n * n)
        sr = self.spec.start_rows
        for r in range(n):
            for c in range(n):
                if (r + c) % 2 != self.dark_parity:
                    continue
                if r < sr:
                    self.cells[r * n + c] = BLACK_MAN
                elif r >= n - sr:
                    self.cells[r * n + c] = WHITE_MAN
        self.turn = turn
        self.no_progress_ply = 0
        self._history.clear()
        self._position_counts.clear()
        self._record_position()

    def copy(self) -> "CheckersBoard":
        b = CheckersBoard(self.spec, dark_parity=self.dark_parity, empty=True, turn=self.turn)
        b.cells = self.cells.copy()
        b.no_progress_ply = self.no_progress_ply
        b._position_counts = self._position_counts.copy()
        return b

    def _pos_key(self) -> Tuple[int, Tuple[int, ...]]:
        return (self.turn, tuple(self.cells))

    def _record_position(self) -> None:
        key = self._pos_key()
        self._position_counts[key] = self._position_counts.get(key, 0) + 1

    def get(self, r: int, c: int) -> int:
        return self.cells[r * self.size + c]

    def set(self, r: int, c: int, piece: int) -> None:
        self.cells[r * self.size + c] = piece

    def is_playable(self, r: int, c: int) -> bool:
        return 0 <= r < self.size and 0 <= c < self.size and ((r + c) % 2 == self.dark_parity)

    def piece_counts(self) -> Tuple[int, int, int, int]:
        """Devuelve (w_men, w_kings, b_men, b_kings)."""
        wm = wk = bm = bk = 0
        for p in self.cells:
            if p == WHITE_MAN:
                wm += 1
            elif p == WHITE_KING:
                wk += 1
            elif p == BLACK_MAN:
                bm += 1
            elif p == BLACK_KING:
                bk += 1
        return wm, wk, bm, bk

    def promotion_row(self, color: int) -> int:
        return 0 if color == WHITE else self.size - 1

    # ------------------------------------------------------------------ #
    # Generación de jugadas legales
    # ------------------------------------------------------------------ #
    def legal_moves(self, color: Optional[int] = None) -> List[Move]:
        side = self.turn if color is None else color
        captures = self._generate_captures(side)
        if captures and self.spec.mandatory_capture:
            if self.spec.majority_capture:
                max_len = max(len(m.captured) for m in captures)
                captures = [m for m in captures if len(m.captured) == max_len]
            if self.spec.quality_capture:
                max_kings = max(
                    sum(1 for r, c in m.captured if is_king(self.cells[r * self.size + c]))
                    for m in captures
                )
                captures = [
                    m
                    for m in captures
                    if sum(1 for r, c in m.captured if is_king(self.cells[r * self.size + c])) == max_kings
                ]
            return captures

        quiet = self._generate_quiet_moves(side)
        return captures + quiet if captures else quiet

    def _generate_quiet_moves(self, side: int) -> List[Move]:
        n = self.size
        cells = self.cells
        moves: List[Move] = []
        fwd = -1 if side == WHITE else 1
        promo_row = self.promotion_row(side)
        flying = self.spec.flying_kings

        for idx, p in enumerate(cells):
            if p == EMPTY or (p > 0) != (side == WHITE):
                continue
            r, c = divmod(idx, n)
            king = is_king(p)
            if not king:
                nr = r + fwd
                if 0 <= nr < n:
                    for dc in (-1, 1):
                        nc = c + dc
                        if 0 <= nc < n and cells[nr * n + nc] == EMPTY:
                            moves.append(Move(path=((r, c), (nr, nc)), promotes=(nr == promo_row)))
            else:
                if not flying:
                    for dr, dc in DIAGONALS:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < n and 0 <= nc < n and cells[nr * n + nc] == EMPTY:
                            moves.append(Move(path=((r, c), (nr, nc)), promotes=False))
                else:
                    for dr, dc in DIAGONALS:
                        nr, nc = r + dr, c + dc
                        while 0 <= nr < n and 0 <= nc < n and cells[nr * n + nc] == EMPTY:
                            moves.append(Move(path=((r, c), (nr, nc)), promotes=False))
                            nr += dr
                            nc += dc
        return moves

    def _generate_captures(self, side: int) -> List[Move]:
        n = self.size
        cells = self.cells
        all_captures: List[Move] = []

        for idx, p in enumerate(cells):
            if p == EMPTY or (p > 0) != (side == WHITE):
                continue
            r, c = divmod(idx, n)
            # Temporalmente levantamos la pieza de su origen para que pueda
            # aterrizar en su propia casilla tras un bucle de 4 saltos (regla FMJD).
            cells[idx] = EMPTY
            try:
                chains = self._dfs_captures(r, c, p, side, set())
            finally:
                cells[idx] = p

            promo_row = self.promotion_row(side)
            for path, cap_list in chains:
                promotes = (not is_king(p)) and (path[-1][0] == promo_row)
                all_captures.append(
                    Move(path=((r, c),) + path, captured=cap_list, promotes=promotes)
                )
        return all_captures

    def _dfs_captures(
        self,
        r: int,
        c: int,
        piece: int,
        side: int,
        captured: set,
    ) -> List[Tuple[Tuple[Tuple[int, int], ...], Tuple[Tuple[int, int], ...]]]:
        n = self.size
        cells = self.cells
        king = is_king(piece)
        fwd = -1 if side == WHITE else 1
        promo_row = self.promotion_row(side)
        results: List[Tuple[Tuple[Tuple[int, int], ...], Tuple[Tuple[int, int], ...]]] = []

        if not king:
            dirs = DIAGONALS if self.spec.men_capture_backwards else ((fwd, -1), (fwd, 1))
            for dr, dc in dirs:
                mr, mc = r + dr, c + dc
                lr, lc = r + 2 * dr, c + 2 * dc
                if not (0 <= lr < n and 0 <= lc < n):
                    continue
                if (mr, mc) in captured:
                    continue
                mid = cells[mr * n + mc]
                if mid == EMPTY or (mid > 0) == (side == WHITE):
                    continue
                if cells[lr * n + lc] != EMPTY:
                    continue

                # Si llega a la fila de coronación y la variante detiene el salto:
                if lr == promo_row and self.spec.promote_mid_jump_stops:
                    results.append((((lr, lc),), ((mr, mc),)))
                    continue

                captured.add((mr, mc))
                sub = self._dfs_captures(lr, lc, piece, side, captured)
                captured.remove((mr, mc))
                if sub:
                    for spath, scaps in sub:
                        results.append((((lr, lc),) + spath, ((mr, mc),) + scaps))
                else:
                    results.append((((lr, lc),), ((mr, mc),)))
        else:
            if not self.spec.flying_kings:
                for dr, dc in DIAGONALS:
                    mr, mc = r + dr, c + dc
                    lr, lc = r + 2 * dr, c + 2 * dc
                    if not (0 <= lr < n and 0 <= lc < n):
                        continue
                    if (mr, mc) in captured:
                        continue
                    mid = cells[mr * n + mc]
                    if mid == EMPTY or (mid > 0) == (side == WHITE):
                        continue
                    if cells[lr * n + lc] != EMPTY:
                        continue
                    captured.add((mr, mc))
                    sub = self._dfs_captures(lr, lc, piece, side, captured)
                    captured.remove((mr, mc))
                    if sub:
                        for spath, scaps in sub:
                            results.append((((lr, lc),) + spath, ((mr, mc),) + scaps))
                    else:
                        results.append((((lr, lc),), ((mr, mc),)))
            else:
                # Rey volador: recorre la diagonal hasta encontrar 1 pieza rival,
                # luego puede aterrizar en cualquier casilla libre detrás de ella.
                for dr, dc in DIAGONALS:
                    sr, sc = r + dr, c + dc
                    while 0 <= sr < n and 0 <= sc < n and cells[sr * n + sc] == EMPTY:
                        sr += dr
                        sc += dc
                    if not (0 <= sr < n and 0 <= sc < n):
                        continue
                    if (sr, sc) in captured:
                        continue
                    enemy = cells[sr * n + sc]
                    if enemy == EMPTY or (enemy > 0) == (side == WHITE):
                        continue

                    # Recolectar posibles casillas de aterrizaje detrás del rival
                    landings: List[Tuple[int, int]] = []
                    lr, lc = sr + dr, sc + dc
                    while 0 <= lr < n and 0 <= lc < n and cells[lr * n + lc] == EMPTY:
                        landings.append((lr, lc))
                        lr += dr
                        lc += dc
                    if not landings:
                        continue

                    # Si algún aterrizaje permite seguir capturando, SOLO esos son válidos
                    # (regla estándar de rey volador en españolas/brasileñas/internacionales).
                    captured.add((sr, sc))
                    continuing: List[Tuple[Tuple[Tuple[int, int], ...], Tuple[Tuple[int, int], ...]]] = []
                    for ar, ac in landings:
                        sub = self._dfs_captures(ar, ac, piece, side, captured)
                        for spath, scaps in sub:
                            continuing.append((((ar, ac),) + spath, ((sr, sc),) + scaps))
                    captured.remove((sr, sc))

                    if continuing:
                        results.extend(continuing)
                    else:
                        for ar, ac in landings:
                            results.append((((ar, ac),), ((sr, sc),)))

        return results

    # ------------------------------------------------------------------ #
    # Aplicar / Deshacer jugadas
    # ------------------------------------------------------------------ #
    def push(self, move: Move) -> None:
        n = self.size
        sr, sc = move.start
        er, ec = move.end
        piece = self.cells[sr * n + sc]
        if piece == EMPTY:
            raise ValueError(f"No hay pieza en {move.start} para ejecutar {move}")

        captured_pieces = tuple(self.cells[r * n + c] for r, c in move.captured)
        self._history.append(
            _UndoRecord(
                move=move,
                moved_piece=piece,
                captured_pieces=captured_pieces,
                prev_no_progress=self.no_progress_ply,
                prev_turn=self.turn,
            )
        )

        self.cells[sr * n + sc] = EMPTY
        for r, c in move.captured:
            self.cells[r * n + c] = EMPTY

        if move.promotes:
            new_piece = WHITE_KING if piece > 0 else BLACK_KING
        else:
            new_piece = piece
        self.cells[er * n + ec] = new_piece

        if move.is_capture or not is_king(piece):
            self.no_progress_ply = 0
        else:
            self.no_progress_ply += 1

        self.turn = -self.turn
        self._record_position()

    def pop(self) -> Move:
        if not self._history:
            raise IndexError("No hay jugadas para deshacer")
        key = self._pos_key()
        cnt = self._position_counts.get(key, 0)
        if cnt <= 1:
            self._position_counts.pop(key, None)
        else:
            self._position_counts[key] = cnt - 1

        rec = self._history.pop()
        n = self.size
        sr, sc = rec.move.start
        er, ec = rec.move.end
        self.cells[er * n + ec] = EMPTY
        for (r, c), cp in zip(rec.move.captured, rec.captured_pieces):
            self.cells[r * n + c] = cp
        self.cells[sr * n + sc] = rec.moved_piece
        self.no_progress_ply = rec.prev_no_progress
        self.turn = rec.prev_turn
        return rec.move

    # ------------------------------------------------------------------ #
    # Estado de fin de partida y serialización
    # ------------------------------------------------------------------ #
    def is_draw(self) -> bool:
        if self.no_progress_ply >= 80:
            return True
        if self._position_counts.get(self._pos_key(), 0) >= 3:
            return True
        return False

    def is_game_over(self) -> bool:
        if self.is_draw():
            return True
        return len(self.legal_moves()) == 0

    def winner(self) -> Optional[int]:
        """Devuelve WHITE, BLACK, 0 (empate) o None (en curso)."""
        if self.is_draw():
            return 0
        if len(self.legal_moves()) == 0:
            return -self.turn
        return None

    def result_text(self) -> str:
        w = self.winner()
        if w is None:
            return "*"
        if w == 0:
            return "1/2-1/2 (Tablas)"
        return "1-0 (Ganan Blancas)" if w == WHITE else "0-1 (Ganan Negras)"

    def to_grid(self, white_at_bottom: bool = True) -> List[List[str]]:
        """Grid visual N×N con etiquetas ('empty','wM','wK','bM','bK')."""
        n = self.size
        grid: List[List[str]] = []
        for sr in range(n):
            row: List[str] = []
            for sc in range(n):
                r = sr if white_at_bottom else (n - 1 - sr)
                c = sc if white_at_bottom else (n - 1 - sc)
                row.append(PIECE_LABELS[self.cells[r * n + c]])
            grid.append(row)
        return grid

    @classmethod
    def from_grid(
        cls,
        grid: Sequence[Sequence[str]],
        variant: str | VariantSpec = "american",
        *,
        white_at_bottom: bool = True,
        turn: int = WHITE,
        dark_parity: Optional[int] = None,
    ) -> "CheckersBoard":
        spec = get_variant(variant) if isinstance(variant, str) else variant
        n = spec.size
        if len(grid) != n or any(len(row) != n for row in grid):
            raise ValueError(f"Se esperaba un grid {n}×{n}")

        # Si no se especifica paridad, inferir en qué paridad caen las piezas detectadas
        if dark_parity is None:
            p0 = p1 = 0
            for sr in range(n):
                for sc in range(n):
                    if grid[sr][sc] != "empty":
                        r = sr if white_at_bottom else (n - 1 - sr)
                        c = sc if white_at_bottom else (n - 1 - sc)
                        if (r + c) % 2 == 0:
                            p0 += 1
                        else:
                            p1 += 1
            if p0 > p1:
                dark_parity = 0
            elif p1 > p0:
                dark_parity = 1
            else:
                dark_parity = spec.dark_parity

        board = cls(spec, dark_parity=dark_parity, empty=True, turn=turn)
        for sr in range(n):
            for sc in range(n):
                label = grid[sr][sc]
                piece = LABEL_TO_PIECE.get(label, EMPTY)
                r = sr if white_at_bottom else (n - 1 - sr)
                c = sc if white_at_bottom else (n - 1 - sc)
                if piece != EMPTY and (r + c) % 2 == board.dark_parity:
                    board.cells[r * n + c] = piece
        board._position_counts.clear()
        board._record_position()
        return board

    def to_compact_str(self) -> str:
        """Representación compacta tipo FEN para mostrar en la interfaz."""
        n = self.size
        sym = {EMPTY: ".", WHITE_MAN: "w", WHITE_KING: "W", BLACK_MAN: "b", BLACK_KING: "B"}
        rows = []
        for r in range(n):
            row_chars = [sym[self.cells[r * n + c]] for c in range(n) if (r + c) % 2 == self.dark_parity]
            rows.append("".join(row_chars))
        side = "W" if self.turn == WHITE else "B"
        return f"{self.spec.id}:{side}:{'/'.join(rows)}"


def infer_white_at_bottom(grid: Sequence[Sequence[str]]) -> bool:
    """Infiere si las fichas claras (wM/wK) están en la mitad inferior del tablero."""
    n = len(grid)
    mid = (n - 1) / 2.0
    score = 0.0
    for r in range(n):
        pos = r - mid
        for c in range(n):
            lbl = grid[r][c]
            if lbl == "empty":
                continue
            sign = 1.0 if lbl[0] == "w" else -1.0
            weight = 1.5 if lbl[1] == "M" else 0.7
            score += sign * weight * pos
    return score >= 0.0
