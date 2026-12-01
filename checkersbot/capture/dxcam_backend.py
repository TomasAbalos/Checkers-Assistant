import time
from typing import Optional

import numpy as np

from .base import Region


class DxcamCapturer:
    """Captura rápida por Desktop Duplication en Windows."""

    name = "dxcam"

    def __init__(self):
        import dxcam

        self._cam = dxcam.create(output_color="BGR")
        if self._cam is None:
            raise RuntimeError("dxcam no pudo inicializar la captura")
        self._last: Optional[np.ndarray] = None

    @property
    def scale(self) -> float:
        return 1.0

    def grab(self, region: Optional[Region] = None) -> np.ndarray:
        frame = self._cam.grab()
        if frame is not None:
            self._last = frame
        elif self._last is None:
            deadline = time.time() + 2.0
            while self._last is None and time.time() < deadline:
                frame = self._cam.grab()
                if frame is not None:
                    self._last = frame
                else:
                    time.sleep(0.005)
            if self._last is None:
                raise RuntimeError("dxcam no produjo cuadros de pantalla")
        img = self._last
        if region is not None:
            left, top, right, bottom = region
            img = img[top:bottom, left:right]
        return np.ascontiguousarray(img)

    def close(self) -> None:
        self._cam.release()
