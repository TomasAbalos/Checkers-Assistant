"""Interfaz de línea de comandos para Checkers Assistant."""

from __future__ import annotations

import argparse
import sys

from .capture import get_capturer
from .config import load_settings
from .engine.ai import CheckersAI
from .rules import VARIANTS, CheckersBoard


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="checkersbot",
        description="Asistente visual y motor de IA para Damas multi-variante",
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("gui", help="Abrir interfaz gráfica (Práctica + Overlay)")

    ov = sub.add_parser("overlay", help="Ejecutar modo asistente en consola detectando el tablero")
    ov.add_argument("--variant", choices=list(VARIANTS), default="american")
    ov.add_argument("--difficulty", type=int, default=4, choices=range(1, 6))
    ov.add_argument("--time", type=float, default=0.5, dest="move_time")
    ov.add_argument("--depth", type=int)
    ov.add_argument("--capture", choices=["auto", "mss", "dxcam"], default="auto")
    ov.add_argument("--turn", choices=["my_turn", "opponent_turn", "white", "black"], default="my_turn")

    bench = sub.add_parser("bench", help="Probar velocidad y cálculo del motor de IA")
    bench.add_argument("--variant", choices=list(VARIANTS), default="american")
    bench.add_argument("--depth", type=int, default=6)
    return parser


def cmd_gui() -> None:
    from .gui.main_window import run_gui

    run_gui()


def cmd_overlay(args) -> None:
    from .game import CheckersSession
    from .vision.recognizer import CheckersRecognizer

    capturer = get_capturer(args.capture)
    try:
        session = CheckersSession(
            capturer=capturer,
            ai=CheckersAI(difficulty=args.difficulty),
            recognizer=CheckersRecognizer(),
            variant=args.variant,
            depth_mode=args.depth is not None,
            depth=args.depth or 8,
            move_time=args.move_time,
            difficulty=args.difficulty,
            initial_turn=args.turn,
        )
        session.run()
    finally:
        capturer.close()


def cmd_bench(args) -> None:
    board = CheckersBoard(args.variant)
    ai = CheckersAI(difficulty=5)
    res = ai.best_move(board, depth=args.depth)
    mv = res.move.to_algebraic(board.size) if res.move else "—"
    print(
        f"[{board.spec.name}] mejor={mv} eval={res.score_text} "
        f"prof={res.depth} nodos={res.nodes} tiempo={res.elapsed:.3f}s"
    )


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None or args.command == "gui":
        cmd_gui()
        return
    try:
        if args.command == "overlay":
            cmd_overlay(args)
        elif args.command == "bench":
            cmd_bench(args)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        sys.exit(str(exc))
    except KeyboardInterrupt:
        sys.exit("\nInterrumpido")


if __name__ == "__main__":
    main()
