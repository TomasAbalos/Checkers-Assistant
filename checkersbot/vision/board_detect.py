"""Detección automática de tableros de damas N×N (8×8 y 10×10) en pantalla."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

Region = Tuple[int, int, int, int]


def _get_all_sequences(seq: np.ndarray, min_seq_len: int, err_px: int = 5):
    """Todas las subsecuencias equiespaciadas (tolerancia err_px) de largo >= min_seq_len."""
    if len(seq) < min_seq_len:
        return []
    seqs = []
    for i in range(len(seq) - 1):
        for j in range(i + 1, len(seq)):
            duplicate = False
            for prev in seqs:
                for k in range(len(prev) - 1):
                    if seq[i] == prev[k] and seq[j] == prev[k + 1]:
                        duplicate = True
                        break
                if duplicate:
                    break
            if duplicate:
                continue
            d = int(seq[j] - seq[i])
            if d < max(err_px, 12):
                continue
            s = [int(seq[i]), int(seq[j])]
            n = s[-1] + d
            while np.abs(seq - n).min() < err_px:
                n = int(seq[np.abs(seq - n).argmin()])
                s.append(n)
                n = s[-1] + d
            if len(s) >= min_seq_len:
                seqs.append(np.array(s))
    return seqs


def _nonmax_suppress_1d(arr: np.ndarray, winsize: int = 5) -> np.ndarray:
    out = arr.copy()
    for i in range(out.size):
        left = arr[max(0, i - winsize) : i] if i > 0 else np.zeros(1)
        right = arr[i + 1 : min(arr.size - 1, i + winsize)] if i < out.size - 2 else np.zeros(1)
        if left.size and arr[i] < left.max():
            out[i] = 0
        elif right.size and arr[i] <= right.max():
            out[i] = 0
    return out


def _trim_sequence(seq: np.ndarray, vals: np.ndarray, internal_lines: int):
    if len(seq) > internal_lines + 2:
        while len(seq) > internal_lines:
            if vals[0] > vals[-1]:
                seq, vals = seq[:-1], vals[:-1]
            else:
                seq, vals = seq[1:], vals[1:]
    return seq, vals


def _crop_padded(img: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    h, w = img.shape
    out = np.zeros((max(1, y1 - y0), max(1, x1 - x0)), img.dtype)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x1), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def detect_board_corners(
    gray: np.ndarray,
    board_size: int = 8,
    noise_threshold: float = 5000.0,
) -> Optional[np.ndarray]:
    """Detecta un tablero cuadrado board_size × board_size (8 o 10) en una imagen en grises."""
    internal = board_size - 1  # 7 para 8×8, 9 para 10×10

    grad_rows, grad_cols = np.gradient(gray.astype(float))
    r_pos, r_neg = np.clip(grad_rows, 0, None), np.clip(-grad_rows, 0, None)
    c_pos, c_neg = np.clip(grad_cols, 0, None), np.clip(-grad_cols, 0, None)

    hough_rows = r_pos.sum(axis=1) * r_neg.sum(axis=1)
    hough_cols = c_pos.sum(axis=0) * c_neg.sum(axis=0)

    if hough_rows.max() <= 0 or hough_cols.max() <= 0:
        return None
    if min(hough_rows.std() / hough_rows.size, hough_cols.std() / hough_cols.size) < noise_threshold:
        return None

    hough_rows = _nonmax_suppress_1d(hough_rows) / hough_rows.max()
    hough_cols = _nonmax_suppress_1d(hough_cols) / hough_cols.max()
    hough_rows[hough_rows < 0.2] = 0
    hough_cols[hough_cols < 0.2] = 0

    lines_y = np.where(hough_rows)[0]
    lines_x = np.where(hough_cols)[0]
    vals_y = hough_rows[lines_y]
    vals_x = hough_cols[lines_x]

    seqs_y = _get_all_sequences(lines_y, min_seq_len=internal)
    seqs_x = _get_all_sequences(lines_x, min_seq_len=internal)
    if not seqs_y or not seqs_x:
        return None

    seqs_y_vals = [vals_y[[v in seq for v in lines_y]] for seq in seqs_y]
    seqs_x_vals = [vals_x[[v in seq for v in lines_x]] for seq in seqs_x]
    for i in range(len(seqs_y)):
        seqs_y[i], seqs_y_vals[i] = _trim_sequence(seqs_y[i], seqs_y_vals[i], internal)
    for i in range(len(seqs_x)):
        seqs_x[i], seqs_x_vals[i] = _trim_sequence(seqs_x[i], seqs_x_vals[i], internal)

    best_y = seqs_y[int(np.argmax([np.mean(v) for v in seqs_y_vals]))]
    best_x = seqs_x[int(np.argmax([np.mean(v) for v in seqs_x_vals]))]

    sub_y = [best_y[k : k + internal] for k in range(len(best_y) - internal + 1)]
    sub_x = [best_x[k : k + internal] for k in range(len(best_x) - internal + 1)]

    dy = int(np.median(np.diff(best_y)))
    dx = int(np.median(np.diff(best_x)))
    if dy <= 8 or dx <= 8:
        return None
    x0, y0 = int(best_x[0] - dx), int(best_y[0] - dy)
    x1, y1 = int(best_x[-1] + dx), int(best_y[-1] + dy)
    crop = _crop_padded(gray, x0, y0, x1, y1)

    cell = 8
    quad = np.ones((cell, cell), dtype=np.float32)
    pair = np.vstack([np.hstack([quad, -quad]), np.hstack([-quad, quad])])
    tiles = board_size // 2
    kernel = np.tile(pair, (tiles, tiles))
    kernel = kernel / np.linalg.norm(kernel)
    target_px = board_size * cell

    best_score = None
    final = None
    for sx in sub_x:
        for sy in sub_y:
            rx0 = int(sx[0] - dx - x0)
            ry0 = int(sy[0] - dy - y0)
            rx1 = int(sx[-1] + dx - x0)
            ry1 = int(sy[-1] + dy - y0)
            sub = crop[max(0, ry0) : ry1, max(0, rx0) : rx1]
            if sub.size == 0:
                continue
            sub_r = cv2.resize(sub, (target_px, target_px), interpolation=cv2.INTER_NEAREST)
            score = abs(float(np.sum(kernel * sub_r)))
            if best_score is None or score > best_score:
                best_score = score
                final = np.array([rx0 + x0, ry0 + y0, rx1 + x0, ry1 + y0])
    return final


def locate_board(img_bgr: np.ndarray, board_size: int = 8) -> Optional[Region]:
    """Localiza el tablero N×N probando múltiples estrategias de contraste."""
    height, width = img_bgr.shape[:2]
    gray_raw = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    _, thresh_fixed = cv2.threshold(img_bgr, 169, 255, cv2.THRESH_BINARY)
    gray_fixed = cv2.cvtColor(thresh_fixed, cv2.COLOR_BGR2GRAY)

    _, gray_otsu = cv2.threshold(gray_raw, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    for candidate in (gray_fixed, gray_otsu, gray_raw):
        corners = detect_board_corners(candidate, board_size=board_size)
        if corners is None:
            continue
        x0, y0, x1, y1 = (int(v) for v in corners)
        w, h = x1 - x0, y1 - y0
        if h <= 40 or w <= 40 or abs(1.0 - w / h) > 0.06:
            continue
        return (max(0, x0), max(0, y0), min(width, x1), min(height, y1))

    return None
