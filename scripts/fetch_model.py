#!/usr/bin/env python3
"""Download the MediaPipe hand landmark model into models/."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gesture_control.tracker import MODEL_URL, ensure_model  # noqa: E402

if __name__ == "__main__":
    target = ROOT / "models" / "hand_landmarker.task"
    path = ensure_model(target, MODEL_URL)
    print(f"model ready: {path} ({path.stat().st_size / 1e6:.1f} MB)")
