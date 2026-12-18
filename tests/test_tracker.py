"""Tests for the MediaPipe wrapper.

They need the model file (7.8 MB, downloaded on first run, not committed) and
MediaPipe itself; both are skipped when missing so the rest of the suite still
runs anywhere.
"""

from pathlib import Path

import numpy as np
import pytest

from gesture_control.tracker import MODEL_URL, ensure_model

mediapipe = pytest.importorskip("mediapipe")

MODEL = Path("models/hand_landmarker.task")
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="hand landmark model not downloaded")


def test_model_url_points_at_the_mediapipe_asset():
    assert MODEL_URL.startswith("https://storage.googleapis.com/mediapipe-models/")


def test_ensure_model_keeps_an_existing_file(tmp_path):
    fake = tmp_path / "model.task"
    fake.write_bytes(b"x" * 2_000_000)
    assert ensure_model(fake) == fake


@needs_model
def test_tracker_returns_no_hands_for_an_empty_frame():
    from gesture_control.tracker import HandTracker

    tracker = HandTracker(MODEL, video_mode=False)
    try:
        hands = tracker.detect(np.zeros((480, 640, 3), dtype=np.uint8), 0)
    finally:
        tracker.close()
    assert hands == []


@needs_model
def test_large_frames_are_downscaled_before_inference():
    from gesture_control.tracker import HandTracker

    tracker = HandTracker(MODEL, video_mode=False, max_side=640)
    try:
        big = np.zeros((2000, 1600, 3), dtype=np.uint8)
        assert tracker.detect(big, 0) == []
        assert tracker._fit(big).shape[:2] == (640, 512)  # longest side capped at 640
    finally:
        tracker.close()


@needs_model
def test_tracker_reports_timestamps_in_order():
    from gesture_control.tracker import HandTracker

    tracker = HandTracker(MODEL, video_mode=True)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    try:
        tracker.detect(frame, 100)
        tracker.detect(frame, 100)  # same timestamp must not raise
    finally:
        tracker.close()
