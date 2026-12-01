import configparser
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Settings:
    variant: str = "american"
    difficulty: int = 4  # 1..5
    depth: int = 8
    move_time: float = 0.50
    capture: str = "auto"
    confidence_floor: float = 0.60
    model_path: Path = REPO_ROOT / "models" / "checkers_classifier.onnx"


def load_settings(ini_path: str | Path = "default.ini") -> Settings:
    settings = Settings()
    parser = configparser.ConfigParser()
    if not parser.read(ini_path):
        return settings
    eng = parser["Engine Default Settings"] if parser.has_section("Engine Default Settings") else {}
    vis = parser["Vision Settings"] if parser.has_section("Vision Settings") else {}
    settings.variant = str(eng.get("variant", settings.variant)).strip().lower()
    settings.difficulty = int(eng.get("difficulty", settings.difficulty))
    settings.depth = int(eng.get("depth", settings.depth))
    settings.move_time = float(eng.get("time", settings.move_time))
    settings.capture = str(vis.get("capture", settings.capture)).strip().lower()
    settings.confidence_floor = float(vis.get("confidence_floor", settings.confidence_floor))
    return settings
