"""Synthetic hands.

There is no camera in the machine this project was built on, so the geometry
that turns a hand shape into a gesture is exercised with hands built from
forward kinematics instead. Each finger is a chain of three segments bent by a
curl angle, which produces every gesture in the map with realistic joint
angles, and it lets the tests assert exact behaviour.

The same generator draws the demo clip in ``scripts/make_synthetic_demo.py``.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .gestures import Gesture
from .landmarks import (
    FINGERS,
    Hand,
    THUMB_CMC,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
)

# Local hand space: wrist at the origin, fingers pointing towards -y (up the
# image), thumb towards -x. Units are fractions of a hand, scaled later.
MCP_LOCAL: Dict[str, Tuple[float, float]] = {
    "index": (-0.20, -0.56),
    "middle": (-0.02, -0.62),
    "ring": (0.16, -0.56),
    "pinky": (0.32, -0.48),
}
SEGMENTS: Dict[str, Tuple[float, float, float]] = {
    "index": (0.17, 0.10, 0.07),
    "middle": (0.19, 0.11, 0.07),
    "ring": (0.17, 0.10, 0.07),
    "pinky": (0.13, 0.08, 0.06),
}
CURL_SHARE = (0.30, 0.40, 0.30)  # how the curl is split over the three joints

THUMB_CMC_LOCAL = (-0.22, -0.10)
THUMB_SEGMENTS = (0.20, 0.16, 0.12)
THUMB_OPEN_DIR = (-0.78, -0.62)

DEFAULT_CURLS: Dict[Gesture, Dict[str, float]] = {
    Gesture.OPEN_PALM: {"index": 0.06, "middle": 0.06, "ring": 0.06, "pinky": 0.06},
    Gesture.FIST: {"index": 1.30, "middle": 1.32, "ring": 1.30, "pinky": 1.28},
    Gesture.INDEX_ONLY: {"index": 0.08, "middle": 1.30, "ring": 1.30, "pinky": 1.28},
    Gesture.TWO_FINGER: {"index": 0.08, "middle": 0.08, "ring": 1.30, "pinky": 1.28},
    Gesture.THUMB_UP: {"index": 1.30, "middle": 1.32, "ring": 1.30, "pinky": 1.28},
    Gesture.PINCH: {"index": 0.90, "middle": 0.45, "ring": 0.55, "pinky": 0.65},
    Gesture.NONE: {"index": 1.30, "middle": 0.08, "ring": 0.08, "pinky": 1.28},
}


def _rotate(points: np.ndarray, angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    matrix = np.array([[c, -s], [s, c]])
    return points @ matrix.T


def _finger_points(
    base: np.ndarray,
    direction: np.ndarray,
    lengths: Sequence[float],
    curl: float,
) -> np.ndarray:
    """Chain of three segments starting at ``base``, bending by ``curl``."""
    points = [base]
    angle = math.atan2(direction[1], direction[0])
    current = base
    for share, length in zip(CURL_SHARE, lengths):
        angle += curl * share
        current = current + np.array([math.cos(angle), math.sin(angle)]) * length
        points.append(current)
    return np.array(points)


def _chain_to_target(
    base: np.ndarray,
    target: np.ndarray,
    lengths: Sequence[float],
    bend: float = 0.18,
) -> np.ndarray:
    """Three-segment chain from ``base`` whose tip lands on ``target``.

    The middle joint is pushed sideways by ``bend`` so the chain is bent
    instead of being a straight line, which is what a thumb reaching across a
    fist or pinching against a fingertip looks like.
    """
    delta = target - base
    distance = float(np.linalg.norm(delta))
    unit = delta / distance if distance > 1e-9 else np.array([0.0, -1.0])
    normal = np.array([-unit[1], unit[0]])
    mcp = base + unit * (lengths[0] / sum(lengths) * distance) + normal * bend * distance
    ip = base + unit * ((lengths[0] + lengths[1]) / sum(lengths) * distance) - normal * bend * distance * 0.4
    return np.array([base, mcp, ip, target])


def _thumb_points(
    gesture: Gesture,
    local: np.ndarray,
    curl_map: Dict[str, float],
) -> np.ndarray:
    base = np.array(THUMB_CMC_LOCAL, dtype=float)
    if gesture == Gesture.THUMB_UP:
        return _finger_points(base, np.array((0.04, -1.0)), THUMB_SEGMENTS, 0.0)
    if gesture == Gesture.PINCH:
        # Thumb tip meets the index tip, as it does in a real pinch.
        return _chain_to_target(base, local[8], THUMB_SEGMENTS, bend=0.12)
    if gesture == Gesture.OPEN_PALM:
        return _finger_points(base, np.array(THUMB_OPEN_DIR), THUMB_SEGMENTS, 0.0)
    if gesture == Gesture.FIST:
        # The thumb lies across the folded middle finger.
        return _chain_to_target(base, local[10], THUMB_SEGMENTS, bend=0.20)
    return _finger_points(base, np.array(THUMB_OPEN_DIR), THUMB_SEGMENTS, 1.45)


def make_hand(
    gesture: Gesture | str,
    center: Tuple[float, float] = (0.5, 0.85),
    scale: float = 0.28,
    rotation_deg: float = 0.0,
    handedness: str = "Right",
    curls: Optional[Dict[str, float]] = None,
    score: float = 1.0,
) -> Hand:
    """Build one 21-point hand making ``gesture``."""
    gesture = Gesture(gesture) if isinstance(gesture, str) else gesture
    curl_map = dict(DEFAULT_CURLS[gesture])
    if curls:
        curl_map.update(curls)

    local = np.zeros((21, 2))
    local[WRIST] = (0.0, 0.0)

    for name, (mcp_index, _pip, _dip, _tip) in FINGERS.items():
        base = np.array(MCP_LOCAL[name], dtype=float)
        direction = base / max(np.linalg.norm(base), 1e-9)
        chain = _finger_points(base, direction, SEGMENTS[name], curl_map[name])
        local[mcp_index] = chain[0]
        local[mcp_index + 1] = chain[1]
        local[mcp_index + 2] = chain[2]
        local[mcp_index + 3] = chain[3]

    thumb = _thumb_points(gesture, local, curl_map)
    local[THUMB_CMC] = thumb[0]
    local[THUMB_MCP] = thumb[1]
    local[THUMB_IP] = thumb[2]
    local[THUMB_TIP] = thumb[3]

    points = _rotate(local * scale, math.radians(rotation_deg))
    points[:, 0] += center[0]
    points[:, 1] += center[1]
    landmarks = np.hstack([points, np.zeros((21, 1))])
    return Hand(landmarks=landmarks, handedness=handedness, score=score)


def make_two_hands(
    left_gesture: Gesture | str,
    right_gesture: Gesture | str,
    left_center: Tuple[float, float] = (0.24, 0.85),
    right_center: Tuple[float, float] = (0.76, 0.85),
    scale: float = 0.24,
) -> list:
    return [
        make_hand(left_gesture, center=left_center, scale=scale, handedness="Left"),
        make_hand(right_gesture, center=right_center, scale=scale, handedness="Right"),
    ]
