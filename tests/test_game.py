import os

from checkersbot.engine.ai import CheckersAI
from checkersbot.game import CheckersSession
from checkersbot.rules import WHITE, CheckersBoard
from checkersbot.vision.recognizer import CheckersRecognizer
from tests.test_vision import render_synthetic_board


class FakeCapturer:
    name = "fake"

    def __init__(self, frame):
        self._frame = frame

    @property
    def scale(self) -> float:
        return 1.0

    def grab(self, region=None):
        if region is None:
            return self._frame.copy()
        l, t, r, b = region
        return self._frame[t:b, l:r].copy()

    def close(self) -> None:
        pass


def test_session_reads_board_and_adopts_resync():
    b = CheckersBoard("american")
    frame, region = render_synthetic_board(b)
    cap = FakeCapturer(frame)
    session = CheckersSession(
        capturer=cap,
        ai=CheckersAI(difficulty=2),
        recognizer=CheckersRecognizer(),
        variant="american",
        manual_region=region,
    )
    read_board, white_bottom = session.read_position()
    assert white_bottom is True
    assert read_board.to_grid(True) == b.to_grid(True)

    # Simular 1 jugada legal y verificar que _adopt_resync la reconoce y cambia el turno
    m = read_board.legal_moves()[0]
    nxt = read_board.copy()
    nxt.push(m)
    adopted = session._adopt_resync(read_board, nxt)
    assert adopted.turn != read_board.turn
    assert adopted.to_grid(True) == nxt.to_grid(True)


def test_gui_smoke_offscreen():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt6.QtWidgets import QApplication

    from checkersbot.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    assert win.practice_board.size == 8
    # Cambiar a Internacionales 10×10 desde la GUI
    win.combo_practice_variant.setCurrentIndex(3)
    assert win.practice_board.size == 10
    win.close()
    app.processEvents()
