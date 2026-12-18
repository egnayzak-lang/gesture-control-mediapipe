"""On-screen overlay: skeleton, mode badge, gesture legend and ink preview.

Everything the user sees while the app runs is drawn here, so the state of the
engine is visible at a glance: which hand is tracked, what gesture was read,
which mode is active and what the last actions were.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .canvas import Canvas
from .engine import MODE_DRAW, MODE_PAUSED, MODE_POINTER, EngineState
from .gestures import Gesture
from .landmarks import CONNECTIONS, Hand

MODE_COLORS = {
    MODE_POINTER: (90, 220, 90),
    MODE_DRAW: (80, 190, 255),
    MODE_PAUSED: (70, 70, 235),
}
MODE_LABELS = {MODE_POINTER: "POINTER", MODE_DRAW: "DRAW", MODE_PAUSED: "PAUSED"}
PANEL = (28, 28, 28)
TEXT = (240, 240, 240)
DIM = (150, 150, 150)

# gesture -> (what it does in pointer mode, in draw mode)
LEGEND: List[Tuple[Gesture, str, str]] = [
    (Gesture.INDEX_ONLY, "move cursor", "draw"),
    (Gesture.PINCH, "left click", "undo"),
    (Gesture.TWO_FINGER, "scroll", "-"),
    (Gesture.OPEN_PALM, "hold: draw mode", "pen up"),
    (Gesture.FIST, "hold: pause", "hold: pointer"),
    (Gesture.THUMB_UP, "hold: enter", "hold: enter"),
]


def _panel(frame: np.ndarray, top_left: Tuple[int, int], size: Tuple[int, int], alpha: float = 0.55) -> None:
    x, y = top_left
    w, h = size
    x2, y2 = min(x + w, frame.shape[1]), min(y + h, frame.shape[0])
    roi = frame[max(y, 0):y2, max(x, 0):x2]
    if roi.size == 0:
        return
    shade = np.full_like(roi, PANEL, dtype=np.uint8)
    cv2.addWeighted(shade, alpha, roi, 1 - alpha, 0, roi)


def draw_skeleton(
    frame: np.ndarray,
    hand: Hand,
    color: Sequence[int] = (255, 255, 255),
    thickness: int = 2,
    radius: int = 3,
) -> None:
    h, w = frame.shape[:2]
    points = [(int(p[0] * w), int(p[1] * h)) for p in hand.xy]
    for a, b in CONNECTIONS:
        cv2.line(frame, points[a], points[b], tuple(int(c) for c in color), thickness, cv2.LINE_AA)
    for index, point in enumerate(points):
        filled = index in (4, 8, 12, 16, 20)
        cv2.circle(frame, point, radius + (1 if filled else 0), tuple(int(c) for c in color), -1 if filled else 1, cv2.LINE_AA)


def draw_hud(
    frame: np.ndarray,
    state: EngineState,
    fps: float,
    note: Optional[str] = None,
    moves: Optional[int] = None,
) -> None:
    h, w = frame.shape[:2]
    _panel(frame, (12, 12), (330, 96))
    label = MODE_LABELS.get(state.mode, state.mode.upper())
    color = MODE_COLORS.get(state.mode, (255, 255, 255))
    cv2.putText(frame, f"MODE  {label}", (24, 44), cv2.FONT_HERSHEY_DUPLEX, 0.8, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"gesture: {state.gesture.label}", (24, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT, 1, cv2.LINE_AA)
    counters = f"hands: {state.hand_count}"
    if moves is not None:
        counters += f"   cursor moves: {moves}"
    cv2.putText(frame, counters, (24, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.5, DIM, 1, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:4.1f} fps", (w - 130, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, DIM, 1, cv2.LINE_AA)
    if note:
        cv2.putText(frame, note, (24, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 200, 240), 1, cv2.LINE_AA)


def draw_legend(frame: np.ndarray, state: EngineState) -> None:
    """Gesture map for the current mode, with the active gesture highlighted."""
    h, w = frame.shape[:2]
    rows = len(LEGEND)
    height = 34 + rows * 26
    _panel(frame, (w - 330, 60), (318, height))
    cv2.putText(frame, "GESTURE MAP", (w - 318, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.5, DIM, 1, cv2.LINE_AA)
    for row, (gesture, pointer_action, draw_action) in enumerate(LEGEND):
        action = draw_action if state.mode == MODE_DRAW else pointer_action
        active = gesture == state.gesture and state.mode != MODE_PAUSED
        color = (80, 230, 255) if active else TEXT
        y = 108 + row * 26
        cv2.putText(frame, gesture.label, (w - 318, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2 if active else 1, cv2.LINE_AA)
        cv2.putText(frame, action, (w - 190, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2 if active else 1, cv2.LINE_AA)


def draw_actions(frame: np.ndarray, lines: Iterable[str], limit: int = 5) -> None:
    recent = list(lines)[-limit:]
    if not recent:
        return
    h = frame.shape[0]
    _panel(frame, (12, h - 40 - 22 * len(recent)), (360, 28 + 22 * len(recent)))
    for row, line in enumerate(recent):
        cv2.putText(
            frame,
            line[:46],
            (24, h - 30 - 22 * (len(recent) - 1 - row)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            DIM,
            1,
            cv2.LINE_AA,
        )


def draw_cursor(frame: np.ndarray, cursor: Optional[Tuple[int, int]], screen, mode: str) -> None:
    """Crosshair at the mapped cursor position, in frame coordinates."""
    if cursor is None or screen is None:
        return
    h, w = frame.shape[:2]
    x = int(cursor[0] / max(screen.width - 1, 1) * (w - 1))
    y = int(cursor[1] / max(screen.height - 1, 1) * (h - 1))
    color = MODE_COLORS.get(mode, (255, 255, 255))
    cv2.circle(frame, (x, y), 10, color, 2, cv2.LINE_AA)
    cv2.line(frame, (x - 16, y), (x + 16, y), color, 1, cv2.LINE_AA)
    cv2.line(frame, (x, y - 16), (x, y + 16), color, 1, cv2.LINE_AA)


def render(
    frame: np.ndarray,
    hands: Sequence[Hand],
    state: EngineState,
    canvas: Canvas,
    fps: float,
    action_lines: Sequence[str] = (),
    screen=None,
    note: Optional[str] = None,
    draw_ink: bool = True,
    moves: Optional[int] = None,
) -> np.ndarray:
    """Draw the whole overlay and return the frame."""
    if draw_ink:
        # Ink is stored in screen pixels; the preview frame is smaller.
        if screen is not None and screen.width > 0 and screen.height > 0:
            ink_scale = (frame.shape[1] / screen.width, frame.shape[0] / screen.height)
        else:
            ink_scale = (1.0, 1.0)
        canvas.render(frame, color=(70, 220, 70), thickness=4, scale=ink_scale)
    for hand in hands:
        is_primary = state.mode != MODE_PAUSED
        color = MODE_COLORS.get(state.mode, (255, 255, 255)) if is_primary else (200, 200, 200)
        draw_skeleton(frame, hand, color=color)
    draw_cursor(frame, state.cursor, screen, state.mode)
    draw_hud(frame, state, fps, note, moves=moves)
    draw_legend(frame, state)
    draw_actions(frame, action_lines)
    return frame
