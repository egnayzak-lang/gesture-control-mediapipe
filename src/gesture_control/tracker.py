"""MediaPipe hand tracking.

Thin wrapper around the MediaPipe Tasks ``HandLandmarker``: bytes in, a list of
:class:`~gesture_control.landmarks.Hand` out. The model file is not committed
(it is 7.8 MB); :func:`ensure_model` downloads it once on first run.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path
from typing import List, Optional

import numpy as np

from .landmarks import Hand

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def ensure_model(path: str | Path, url: str = MODEL_URL) -> Path:
    """Return the model path, downloading it if it is not there yet."""
    model_path = Path(path)
    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading hand landmark model to {model_path} ...", file=sys.stderr)
    with urllib.request.urlopen(url, timeout=120) as response, model_path.open("wb") as handle:
        handle.write(response.read())
    return model_path


class HandTracker:
    """Runs the MediaPipe hand landmark model on video frames."""

    def __init__(
        self,
        model_path: str | Path,
        num_hands: int = 2,
        min_hand_detection_confidence: float = 0.3,
        min_hand_presence_confidence: float = 0.3,
        min_tracking_confidence: float = 0.3,
        video_mode: bool = True,
        max_side: int = 1280,
    ):
        # Imported here so the rest of the package works without MediaPipe.
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._vision = vision
        self._video_mode = video_mode
        self._max_side = int(max_side)
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE,
            num_hands=int(num_hands),
            min_hand_detection_confidence=float(min_hand_detection_confidence),
            min_hand_presence_confidence=float(min_hand_presence_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> List[Hand]:
        """Return the hands found in a BGR frame.

        Very large frames are downscaled before inference: the detector is
        trained on ordinary camera frames, and on a 3071-pixel photo it missed a
        clearly visible hand that it finds at 1280 (see reports/evaluation.md).
        Landmarks are normalized, so they stay valid for the full frame.
        """
        frame_bgr = self._fit(frame_bgr)
        rgb = frame_bgr[:, :, ::-1]  # BGR -> RGB without a copy-heavy cvtColor
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self._video_mode:
            timestamp_ms = int(max(timestamp_ms, self._last_timestamp + 1))
            self._last_timestamp = timestamp_ms
            result = self._landmarker.detect_for_video(image, timestamp_ms)
        else:
            result = self._landmarker.detect(image)

        hands: List[Hand] = []
        for points, handedness in zip(result.hand_landmarks, result.handedness):
            category = handedness[0] if handedness else None
            landmarks = np.array([[p.x, p.y, p.z] for p in points], dtype=float)
            hands.append(
                Hand(
                    landmarks=landmarks,
                    handedness=getattr(category, "category_name", "Unknown") or "Unknown",
                    score=float(getattr(category, "score", 1.0)),
                )
            )
        return hands

    def _fit(self, frame_bgr: np.ndarray) -> np.ndarray:
        if not self._max_side:
            return frame_bgr
        height, width = frame_bgr.shape[:2]
        longest = max(height, width)
        if longest <= self._max_side:
            return frame_bgr
        import cv2  # noqa: PLC0415 - only needed for the resize path

        factor = self._max_side / longest
        return cv2.resize(frame_bgr, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
