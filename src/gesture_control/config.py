"""Configuration loading.

The config is a plain nested dict with defaults merged in from
``configs/config.yaml`` so a partial override file only needs the keys it
changes.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict

import yaml

DEFAULTS: Dict[str, Any] = {
    "camera": {"index": 0, "width": 1280, "height": 720, "fps": 30},
    "tracker": {
        "model": "models/hand_landmarker.task",
        "num_hands": 2,
        "min_hand_detection_confidence": 0.3,
        "min_hand_presence_confidence": 0.3,
        "min_tracking_confidence": 0.3,
        "max_side": 1280,
        "primary_hand": "auto",
    },
    "pointer": {
        "margin": 0.15,
        "mirror": True,
        "smoothing": 0.6,
        "smoothing_beta": 0.02,
    },
    "gestures": {
        "finger_extended_angle": 150.0,
        "thumb_extended_angle": 160.0,
        "thumb_up_min_offset": 0.30,
        "pinch_ratio": 0.42,
        "open_palm_min_fingers": 4,
        "hold_ms": {"open_palm": 400, "fist": 600, "thumb_up": 500},
        "cooldown_ms": {"click": 350, "undo": 400, "command": 800, "mode": 500},
        "scroll": {"deadzone": 0.012, "gain": 400.0, "max_step": 8},
    },
    "modes": {"start": "pointer"},
    "commands": {"thumb_up": "enter"},
}


def _merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


class Config:
    """Thin wrapper giving dotted access to the merged configuration."""

    def __init__(self, data: Dict[str, Any] | None = None):
        self.data = _merge(DEFAULTS, data or {})

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        if path is None:
            return cls()
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"config file not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"config file must contain a mapping: {path}")
        return cls(loaded)

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def __getitem__(self, dotted: str) -> Any:
        return self.get(dotted)
