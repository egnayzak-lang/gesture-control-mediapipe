"""Frame sources: a webcam, a video file, or a scripted synthetic sequence.

The synthetic source is what makes the app runnable on a machine without a
camera: it produces the same ``(frame, timestamp, hands)`` tuples the camera
path produces, so the engine, the overlay and the action backends all run for
real.
"""

from __future__ import annotations

import math
import time
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .gestures import Gesture
from .landmarks import Hand
from .synthetic import make_hand


class FrameSource:
    """Interface shared by every source."""

    def read(self) -> Tuple[Optional[np.ndarray], int, Optional[List[Hand]]]:
        raise NotImplementedError

    def release(self) -> None:
        pass


class WebcamSource(FrameSource):
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, fps: int = 30):
        self.capture = cv2.VideoCapture(int(index))
        if width:
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        if height:
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        if fps:
            self.capture.set(cv2.CAP_PROP_FPS, int(fps))
        if not self.capture.isOpened():
            raise RuntimeError(
                f"could not open camera {index}. On Windows check that the camera is "
                "connected and that desktop apps are allowed to use it "
                "(Settings > Privacy & security > Camera)."
            )
        self._start = time.monotonic()

    def read(self):
        ok, frame = self.capture.read()
        if not ok or frame is None:
            return None, int((time.monotonic() - self._start) * 1000), None
        return frame, int((time.monotonic() - self._start) * 1000), None

    def release(self) -> None:
        self.capture.release()


class VideoFileSource(FrameSource):
    """Replays a recorded clip frame by frame, with its own timeline."""

    def __init__(self, path: str, loop: bool = False):
        self.path = path
        self.loop = loop
        self.capture = cv2.VideoCapture(path)
        if not self.capture.isOpened():
            raise RuntimeError(f"could not open video file: {path}")
        fps = self.capture.get(cv2.CAP_PROP_FPS) or 30.0
        self.fps = float(fps) if fps > 1 else 30.0

    def read(self):
        ok, frame = self.capture.read()
        if not ok or frame is None:
            if self.loop:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.capture.read()
            if not ok or frame is None:
                return None, 0, None
        position = self.capture.get(cv2.CAP_PROP_POS_MSEC)
        timestamp = int(position) if position and position > 0 else int(
            self.capture.get(cv2.CAP_PROP_POS_FRAMES) / self.fps * 1000
        )
        return frame, timestamp, None

    def release(self) -> None:
        self.capture.release()


class SyntheticSource(FrameSource):
    """A scripted sequence of synthetic hands, no camera involved."""

    def __init__(self, fps: int = 30, width: int = 1280, height: int = 720, sequence=None):
        self.fps = int(fps)
        self.width = int(width)
        self.height = int(height)
        self.frames = sequence if sequence is not None else demo_sequence(self.fps)
        self.index = 0
        self._background = _background(self.width, self.height)

    def read(self):
        if self.index >= len(self.frames):
            return None, 0, None
        timestamp, hands = self.frames[self.index]
        self.index += 1
        return self._background.copy(), int(timestamp), hands

    def release(self) -> None:
        pass


def _background(width: int, height: int) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    top = np.array([42, 38, 34], dtype=np.float32)
    bottom = np.array([18, 16, 15], dtype=np.float32)
    for row in range(height):
        weight = row / max(height - 1, 1)
        frame[row, :, :] = (top * (1 - weight) + bottom * weight).astype(np.uint8)
    step = 80
    for x in range(0, width, step):
        cv2.line(frame, (x, 0), (x, height), (34, 32, 30), 1)
    for y in range(0, height, step):
        cv2.line(frame, (0, y), (width, y), (34, 32, 30), 1)
    cv2.putText(
        frame,
        "synthetic hand sequence - no camera",
        (width // 2 - 250, height - 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (90, 90, 90),
        1,
        cv2.LINE_AA,
    )
    return frame


# ---------------------------------------------------------------------------
# The scripted demo
# ---------------------------------------------------------------------------

def _line(start, end):
    def path(weight: float):
        return (
            start[0] + (end[0] - start[0]) * weight,
            start[1] + (end[1] - start[1]) * weight,
        )

    return path


def _circle(centre, radii, turns: float = 1.0):
    def path(weight: float):
        angle = 2.0 * math.pi * turns * weight - math.pi / 2
        return (
            centre[0] + radii[0] * math.cos(angle),
            centre[1] + radii[1] * math.sin(angle),
        )

    return path


def _wave(start, end, amplitude: float = 0.06):
    def path(weight: float):
        x = start[0] + (end[0] - start[0]) * weight
        y = start[1] + (end[1] - start[1]) * weight + amplitude * math.sin(weight * 4.0 * math.pi)
        return (x, y)

    return path


# (duration ms, right-hand gesture, path, left-hand gesture)
_PHASES = (
    (1100, "index_only", _line((0.24, 0.86), (0.72, 0.60)), None),
    (200, "pinch", _line((0.72, 0.60), (0.72, 0.60)), None),
    (220, "index_only", _line((0.72, 0.60), (0.74, 0.62)), None),
    (200, "pinch", _line((0.74, 0.62), (0.74, 0.62)), None),
    (240, "index_only", _line((0.74, 0.62), (0.70, 0.66)), None),
    (560, "two_finger", _line((0.70, 0.86), (0.70, 0.50)), None),
    (220, "index_only", _line((0.70, 0.50), (0.62, 0.60)), None),
    (620, "open_palm", _line((0.58, 0.82), (0.58, 0.82)), None),
    (1900, "index_only", _circle((0.56, 0.62), (0.15, 0.11)), "open_palm"),
    (240, "pinch", _line((0.56, 0.62), (0.56, 0.62)), None),
    (1500, "index_only", _wave((0.34, 0.62), (0.68, 0.62)), None),
    (700, "fist", _line((0.56, 0.84), (0.56, 0.84)), None),
    (700, "thumb_up", _line((0.62, 0.86), (0.62, 0.86)), None),
    (500, "index_only", _line((0.62, 0.86), (0.60, 0.84)), None),
)


def demo_sequence(fps: int = 30) -> List[Tuple[int, List[Hand]]]:
    """Timeline of synthetic hands covering every gesture in the map."""
    frames: List[Tuple[int, List[Hand]]] = []
    timestamp = 0
    step = 1000.0 / max(fps, 1)
    for duration, gesture, path, left_gesture in _PHASES:
        count = max(int(round(duration / step)), 1)
        for i in range(count):
            weight = i / max(count - 1, 1) if count > 1 else 1.0
            center = path(weight)
            hands = [make_hand(gesture, center=center, scale=0.30, handedness="Right")]
            if left_gesture:
                hands.insert(
                    0,
                    make_hand(left_gesture, center=(0.18, 0.84), scale=0.24, handedness="Left"),
                )
            frames.append((timestamp, hands))
            timestamp += int(round(step))
    return frames
