"""Hand landmark geometry.

MediaPipe's hand landmark model returns 21 points per hand in normalized image
coordinates (x, y in 0..1, z relative to the wrist). The index layout is fixed:

    0  wrist
    1  thumb CMC     2  thumb MCP    3  thumb IP      4  thumb tip
    5  index MCP     6  index PIP    7  index DIP     8  index tip
    9  middle MCP   10  middle PIP  11  middle DIP   12  middle tip
   13  ring MCP     14  ring PIP    15  ring DIP     16  ring tip
   17  pinky MCP    18  pinky PIP   19  pinky DIP    20  pinky tip

Everything in this module is plain numpy so it can be unit tested without a
camera or the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import numpy as np

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERS: Dict[str, Tuple[int, int, int, int]] = {
    "index": (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
}

# Bone connections used by the on-screen skeleton.
CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass(frozen=True)
class Hand:
    """One detected hand."""

    landmarks: np.ndarray
    handedness: str = "Unknown"
    score: float = 1.0

    def __post_init__(self) -> None:
        points = np.asarray(self.landmarks, dtype=float)
        if points.ndim != 2 or points.shape[0] != 21:
            raise ValueError(f"expected 21 landmarks, got shape {points.shape}")
        if points.shape[1] == 2:
            points = np.hstack([points, np.zeros((21, 1))])
        if points.shape[1] != 3:
            raise ValueError(f"landmarks must be (21, 2) or (21, 3), got {points.shape}")
        object.__setattr__(self, "landmarks", points)

    def point(self, index: int) -> np.ndarray:
        return self.landmarks[index]

    @property
    def xy(self) -> np.ndarray:
        return self.landmarks[:, :2]

    @property
    def key(self) -> str:
        """Stable per-frame identity used for hold timers."""
        return self.handedness or "Unknown"

    @property
    def tip(self) -> np.ndarray:
        """Index fingertip, the pointing point of the hand."""
        return self.point(INDEX_TIP)

    @property
    def palm_center(self) -> np.ndarray:
        return np.mean(self.landmarks[[WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP], :2], axis=0)


def hand_scale(landmarks: np.ndarray) -> float:
    """Palm size in normalized units: wrist to middle-finger MCP.

    Used to make every distance threshold scale invariant, so a hand far from
    the camera and a hand close to it behave the same.
    """
    points = np.asarray(landmarks, dtype=float)
    scale = float(np.linalg.norm(points[MIDDLE_MCP, :2] - points[WRIST, :2]))
    return scale if scale > 1e-6 else 1e-6


def joint_angle(a: Iterable[float], b: Iterable[float], c: Iterable[float]) -> float:
    """Angle in degrees at joint ``b`` between ``a`` and ``c`` (2D)."""
    a = np.asarray(a, dtype=float)[:2]
    b = np.asarray(b, dtype=float)[:2]
    c = np.asarray(c, dtype=float)[:2]
    v1, v2 = a - b, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 180.0
    cosine = float(np.dot(v1, v2) / (n1 * n2))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def finger_curl_angle(landmarks: np.ndarray, finger: str) -> float:
    """Angle at the PIP joint of a finger; ~180 means straight."""
    mcp, pip, _dip, tip = FINGERS[finger]
    points = np.asarray(landmarks, dtype=float)
    return joint_angle(points[mcp], points[pip], points[tip])


def finger_extended(landmarks: np.ndarray, finger: str, min_angle: float = 150.0) -> bool:
    return finger_curl_angle(landmarks, finger) >= min_angle


def thumb_angle(landmarks: np.ndarray) -> float:
    """Angle at the thumb IP joint; ~180 means the thumb is straight."""
    points = np.asarray(landmarks, dtype=float)
    return joint_angle(points[THUMB_MCP], points[THUMB_IP], points[THUMB_TIP])


def thumb_extended(landmarks: np.ndarray, min_angle: float = 160.0) -> bool:
    """A thumb counts as extended when it is straight at the IP joint.

    The joint angle is the only reliable signal here: a thumb tucked into a
    fist is bent at the IP joint, while an open palm and a thumbs up are both
    straight. Which of those two it is depends on where the tip points, and
    that is decided in the classifier.
    """
    return thumb_angle(landmarks) >= min_angle


def pinch_ratio(landmarks: np.ndarray) -> float:
    """Thumb tip to index tip distance in palm-size units."""
    points = np.asarray(landmarks, dtype=float)
    return float(np.linalg.norm(points[THUMB_TIP, :2] - points[INDEX_TIP, :2]) / hand_scale(points))


def finger_states(landmarks: np.ndarray, min_angle: float = 150.0) -> Dict[str, bool]:
    return {name: finger_extended(landmarks, name, min_angle) for name in FINGERS}


def extended_count(landmarks: np.ndarray, min_angle: float = 150.0) -> int:
    return sum(finger_states(landmarks, min_angle).values())


def vertical_offset(landmarks: np.ndarray, start: int, end: int) -> float:
    """How far ``end`` sits above ``start`` in palm-size units (image y is down)."""
    points = np.asarray(landmarks, dtype=float)
    return float((points[start, 1] - points[end, 1]) / hand_scale(points))
