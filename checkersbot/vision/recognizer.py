"""Reconocimiento adaptativo de fichas y damas en tableros N×N (5 clases).

Clases: ['empty', 'wM', 'wK', 'bM', 'bK'].

Funciona sin necesidad de entrenar una red neuronal gracias al análisis en espacio
CIE Lab (inmune a temas de tablero y colores de ficha como blanco/negro, rojo/negro
o madera/crema), con soporte opcional para un clasificador ONNX si existe.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

CLASSES = ["empty", "wM", "wK", "bM", "bK"]
INPUT_SIZE = 48


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _kmeans_2_lab(colors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Separa un conjunto de colores Lab en 2 centroides (claro, oscuro)."""
    # Inicializar con los dos extremos de luminancia (canal L)
    idx_min = int(np.argmin(colors[:, 0]))
    idx_max = int(np.argmax(colors[:, 0]))
    c_dark = colors[idx_min].astype(np.float32).copy()
    c_light = colors[idx_max].astype(np.float32).copy()

    for _ in range(12):
        d_light = np.linalg.norm(colors - c_light, axis=1)
        d_dark = np.linalg.norm(colors - c_dark, axis=1)
        mask_light = d_light <= d_dark
        if mask_light.any():
            c_light = colors[mask_light].mean(axis=0)
        if (~mask_light).any():
            c_dark = colors[~mask_light].mean(axis=0)

    # Garantizar que c_light tenga mayor luminancia (o mayor componente cálida si empatan)
    if c_light[0] < c_dark[0]:
        c_light, c_dark = c_dark, c_light
    return c_light, c_dark


class CheckersRecognizer:
    """Clasifica cada casilla de un tablero N×N en empty/wM/wK/bM/bK."""

    def __init__(self, model_path: Optional[str | Path] = None):
        self._net = None
        if model_path is not None and Path(model_path).is_file():
            self._net = cv2.dnn.readNetFromONNX(str(model_path))
        self.calibrated_colors: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.last_dark_parity: Optional[int] = None

    def reset_calibration(self) -> None:
        self.calibrated_colors = None
        self.last_dark_parity = None

    def detect_dark_parity(self, board_img: np.ndarray, size: int) -> int:
        """Detecta qué paridad ((r+c)%2 == 0 o 1) corresponde a las casillas oscuras."""
        h, w = board_img.shape[:2]
        gray = cv2.cvtColor(board_img, cv2.COLOR_BGR2GRAY)
        vals = {0: [], 1: []}
        for r in range(size):
            y0, y1 = int(r * h / size), int((r + 1) * h / size)
            for c in range(size):
                x0, x1 = int(c * w / size), int((c + 1) * w / size)
                sq = gray[y0:y1, x0:x1]
                sh, sw = sq.shape
                k = max(2, min(sh, sw) // 6)
                corners = np.concatenate(
                    [
                        sq[:k, :k].ravel(),
                        sq[:k, sw - k :].ravel(),
                        sq[sh - k :, :k].ravel(),
                        sq[sh - k :, sw - k :].ravel(),
                    ]
                )
                vals[(r + c) % 2].append(float(np.median(corners)))
        mean0 = float(np.mean(vals[0]))
        mean1 = float(np.mean(vals[1]))
        parity = 0 if mean0 < mean1 else 1
        self.last_dark_parity = parity
        return parity

    def classify_squares(
        self,
        board_img: np.ndarray,
        size: int = 8,
        dark_parity: Optional[int] = None,
    ) -> Tuple[List[List[str]], np.ndarray]:
        if self._net is not None:
            return self._classify_onnx(board_img, size)
        return self._classify_adaptive(board_img, size, dark_parity)

    def _classify_onnx(self, board_img: np.ndarray, size: int) -> Tuple[List[List[str]], np.ndarray]:
        h, w = board_img.shape[:2]
        crops = np.empty((size * size, INPUT_SIZE, INPUT_SIZE, 3), np.uint8)
        for r in range(size):
            y0, y1 = int(r * h / size), int((r + 1) * h / size)
            for c in range(size):
                x0, x1 = int(c * w / size), int((c + 1) * w / size)
                crops[r * size + c] = cv2.resize(
                    board_img[y0:y1, x0:x1], (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA
                )
        blob = cv2.dnn.blobFromImages(crops, 1 / 255.0, (INPUT_SIZE, INPUT_SIZE), swapRB=False)
        self._net.setInput(blob)
        probs = _softmax(np.asarray(self._net.forward()))
        indices = probs.argmax(axis=1)
        confs = probs.max(axis=1).astype(np.float32).reshape(size, size)
        grid = [[CLASSES[indices[r * size + c]] for c in range(size)] for r in range(size)]
        return grid, confs

    def _classify_adaptive(
        self,
        board_img: np.ndarray,
        size: int,
        dark_parity: Optional[int],
    ) -> Tuple[List[List[str]], np.ndarray]:
        parity = self.detect_dark_parity(board_img, size) if dark_parity is None else (dark_parity % 2)
        self.last_dark_parity = parity

        h, w = board_img.shape[:2]
        sq_std = 48
        # Precomputar máscaras radiales normalizadas en casilla 48×48
        yy, xx = np.mgrid[0:sq_std, 0:sq_std]
        cy = (sq_std - 1) / 2.0
        cx = (sq_std - 1) / 2.0
        dist = np.hypot(yy - cy, xx - cx) / (sq_std / 2.0)

        mask_core = dist <= 0.34  # centro interior (corona / estrella de la dama)
        mask_disc = (dist >= 0.34) & (dist <= 0.68)  # cuerpo principal del disco (inmune a puntos de jugada)
        mask_rim = (dist >= 0.58) & (dist <= 0.88)  # borde circular de la ficha
        mask_corners = dist >= 0.96  # esquinas del fondo de la casilla

        grid = [["empty" for _ in range(size)] for _ in range(size)]
        confs = np.full((size, size), 0.99, dtype=np.float32)

        playable_features = []
        corner_labs = []

        for r in range(size):
            y0, y1 = int(r * h / size), int((r + 1) * h / size)
            for c in range(size):
                if (r + c) % 2 != parity:
                    continue
                x0, x1 = int(c * w / size), int((c + 1) * w / size)
                sq_bgr = cv2.resize(board_img[y0:y1, x0:x1], (sq_std, sq_std), interpolation=cv2.INTER_AREA)
                sq_lab = cv2.cvtColor(sq_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
                sq_gray = cv2.cvtColor(sq_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

                gx = cv2.Sobel(sq_gray, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(sq_gray, cv2.CV_32F, 0, 1, ksize=3)
                grad_mag = np.hypot(gx, gy)

                corner_lab = np.median(sq_lab[mask_corners], axis=0)
                disc_lab = np.median(sq_lab[mask_disc], axis=0)
                core_lab = np.median(sq_lab[mask_core], axis=0)

                rim_edge = float(np.mean(grad_mag[mask_rim]))
                core_edge = float(np.mean(grad_mag[mask_core]))
                corner_edge = float(np.mean(grad_mag[mask_corners]))
                disc_std = float(np.std(sq_gray[mask_disc]))
                core_std = float(np.std(sq_gray[mask_core]))

                corner_labs.append(corner_lab)
                playable_features.append(
                    {
                        "r": r,
                        "c": c,
                        "corner_lab": corner_lab,
                        "disc_lab": disc_lab,
                        "core_lab": core_lab,
                        "rim_edge": rim_edge,
                        "core_edge": core_edge,
                        "corner_edge": corner_edge,
                        "disc_std": disc_std,
                        "core_std": core_std,
                    }
                )

        if not playable_features:
            return grid, confs

        global_bg_lab = np.median(np.array(corner_labs), axis=0)

        # 1. Separar casillas ocupadas vs vacías
        occupied = []
        for f in playable_features:
            diff_local = float(np.linalg.norm(f["disc_lab"] - f["corner_lab"]))
            diff_global = float(np.linalg.norm(f["disc_lab"] - global_bg_lab))
            # Usar el mínimo protege contra casillas vacías con resaltado de última jugada
            color_diff = min(diff_local, diff_global + 12.0)
            net_rim = max(0.0, f["rim_edge"] - f["corner_edge"] * 0.7)

            occ_score = max(color_diff / 20.0, net_rim / 28.0)
            is_occ = (color_diff > 17.0) or (net_rim > 26.0 and diff_local > 9.0) or (net_rim > 40.0)
            if is_occ:
                f["occ_conf"] = float(min(0.99, max(0.65, 0.60 + occ_score * 0.20)))
                occupied.append(f)
            else:
                confs[f["r"], f["c"]] = float(min(0.99, max(0.75, 1.0 - occ_score * 0.25)))

        if not occupied:
            return grid, confs

        # 2. Separar fichas claras ('w') vs oscuras ('b') con k-means en Lab
        disc_colors = np.array([f["disc_lab"] for f in occupied], dtype=np.float32)
        if len(occupied) >= 2:
            c_light, c_dark = _kmeans_2_lab(disc_colors)
            sep = float(np.linalg.norm(c_light - c_dark))
            if sep >= 25.0:
                self.calibrated_colors = (c_light, c_dark)
            elif self.calibrated_colors is not None:
                c_light, c_dark = self.calibrated_colors
        elif self.calibrated_colors is not None:
            c_light, c_dark = self.calibrated_colors
        else:
            c_light = np.array([210.0, 128.0, 128.0], dtype=np.float32)
            c_dark = np.array([45.0, 128.0, 128.0], dtype=np.float32)

        by_side = {"w": [], "b": []}
        for f in occupied:
            dl = float(np.linalg.norm(f["disc_lab"] - c_light))
            dd = float(np.linalg.norm(f["disc_lab"] - c_dark))
            side = "w" if dl <= dd else "b"
            margin = abs(dl - dd) / (dl + dd + 1e-5)
            f["side"] = side
            f["color_conf"] = float(min(0.99, max(0.65, 0.65 + margin * 0.40)))
            by_side[side].append(f)

        # 3. Distinguir peón ('M') vs dama/rey ('K') por detalle/contraste en el núcleo central
        for side, items in by_side.items():
            if not items:
                continue
            metrics = []
            for f in items:
                core_contrast = float(np.linalg.norm(f["core_lab"] - f["disc_lab"]))
                king_metric = core_contrast + 0.55 * f["core_edge"] + 0.45 * max(0.0, f["core_std"] - f["disc_std"])
                f["king_metric"] = king_metric
                metrics.append(king_metric)

            med = float(np.median(metrics))
            # Un rey tiene corona/estrella/anillo en el centro con mucho mayor contraste/bordes
            king_thresh = max(34.0, med + 22.0) if len(items) >= 3 else 38.0
            for f in items:
                is_k = f["king_metric"] > king_thresh
                label = f"{side}K" if is_k else f"{side}M"
                grid[f["r"]][f["c"]] = label
                confs[f["r"], f["c"]] = min(f["occ_conf"], f["color_conf"])

        return grid, confs
