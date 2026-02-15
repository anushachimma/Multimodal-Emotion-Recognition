"""Find TESS dataset root: data/tess, data/TESS*, or any folder in project with .wav files."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def find_tess_root() -> str:
    """Return path to folder that contains emotion subfolders (e.g. OAF_angry) with .wav files."""
    # Fixed candidates first
    candidates = [
        PROJECT_ROOT / "data" / "tess",
        PROJECT_ROOT / "data" / "TESS Toronto emotional speech set data",
        PROJECT_ROOT / "data" / "TESS",
        PROJECT_ROOT / "tess",
        PROJECT_ROOT / "TESS Toronto emotional speech set data",
    ]
    for root in candidates:
        if root.exists() and _has_wav(root):
            return str(root)
    # Search project root for any folder containing .wav (e.g. extracted zip here)
    for item in PROJECT_ROOT.iterdir():
        if item.is_dir() and _has_wav(item):
            return str(item)
    for item in (PROJECT_ROOT / "data").iterdir() if (PROJECT_ROOT / "data").exists() else []:
        if item.is_dir() and _has_wav(item):
            return str(item)
    return str(PROJECT_ROOT / "data" / "tess")


def _has_wav(root: Path) -> bool:
    for _, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(".wav"):
                return True
    return False


if __name__ == "__main__":
    print(find_tess_root())
