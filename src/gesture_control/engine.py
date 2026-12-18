"""The gesture engine: gestures in, actions out.

The engine is deliberately free of OpenCV, MediaPipe and pyautogui. It takes a
list of :class:`~gesture_control.landmarks.Hand` objects and a timestamp and
returns a list of :class:`Action` objects. Everything about modes, hold times,
cooldowns and the gesture map lives here, which is why it can be tested
end-to-end with synthetic hands and a recorded backend.

Gesture map (see README for the table):

======================  ===========================  ==========================
gesture                 pointer mode                 draw mode
======================  ===========================  ==========================
index finger            move the cursor              draw a stroke
pinch (thumb + index)   left click                   undo the last stroke
two fingers             scroll                       -
open palm (hold)        switch to draw mode          pen up, keep draw mode
fist (hold)             pause all control            back to pointer mode
thumb up (hold)         press the mapped key         press the mapped key
======================  ===========================  ==========================

In paused mode an open palm resumes pointer mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import landmarks as lm
from .canvas import Canvas
from .config import Config
from .filters import EdgeTrigger, HoldDetector, OneEuroFilter
from .gestures import Gesture, classify
from .pointer import ScreenSize, map_to_screen

MODE_POINTER = "pointer"
MODE_DRAW = "draw"
MODE_PAUSED = "paused"
MODES = (MODE_POINTER, MODE_DRAW, MODE_PAUSED)


@dataclass(frozen=True)
class Action:
    kind: str
    data: Dict[str, object] = field(default_factory=dict)

    def __str__(self) -> str:  # used by logs and the on-screen action list
        if not self.data:
            return self.kind
        detail = ", ".join(f"{k}={v}" for k, v in self.data.items())
        return f"{self.kind}({detail})"


@dataclass
class EngineState:
    mode: str
    gesture: Gesture
    gestures: Dict[str, Gesture]
    cursor: Optional[Tuple[int, int]]
    hand_count: int


class GestureEngine:
    def __init__(self, cfg: Config, screen: ScreenSize, start_mode: Optional[str] = None):
        self.cfg = cfg
        self.screen = screen
        self.mode = (start_mode or cfg.get("modes.start", MODE_POINTER)).lower()
        if self.mode not in MODES:
            raise ValueError(f"unknown start mode {self.mode!r}; expected one of {MODES}")

        min_cutoff = float(cfg.get("pointer.smoothing", 0.6))
        beta = float(cfg.get("pointer.smoothing_beta", 0.02))
        self._fx = OneEuroFilter(min_cutoff, beta)
        self._fy = OneEuroFilter(min_cutoff, beta)

        self._holds: Dict[str, HoldDetector] = {}
        self._click = EdgeTrigger(float(cfg.get("gestures.cooldown_ms.click", 350)))
        self._undo = EdgeTrigger(float(cfg.get("gestures.cooldown_ms.undo", 400)))
        self._command = EdgeTrigger(float(cfg.get("gestures.cooldown_ms.command", 800)))
        self._mode_switch = EdgeTrigger(float(cfg.get("gestures.cooldown_ms.mode", 500)))

        self.canvas = Canvas()
        self.cursor: Optional[Tuple[int, int]] = None
        self.gesture = Gesture.NONE
        self.gestures: Dict[str, Gesture] = {}
        self.hand_count = 0
        self._pen_down = False
        self._scroll_anchor: Optional[float] = None
        self._scroll_acc = 0.0
        self._primary_key: Optional[str] = None

    # -- helpers -----------------------------------------------------------
    @property
    def margin(self) -> float:
        return float(self.cfg.get("pointer.margin", 0.15))

    @property
    def mirror(self) -> bool:
        return bool(self.cfg.get("pointer.mirror", True))

    def hold_ms(self, name: str, default: float) -> float:
        return float(self.cfg.get(f"gestures.hold_ms.{name}", default))

    def select_primary(self, hands: Sequence[lm.Hand]) -> Optional[lm.Hand]:
        """Pick the hand that drives the pointer and the pen."""
        if not hands:
            return None
        wanted = str(self.cfg.get("tracker.primary_hand", "auto")).lower()
        if wanted in ("left", "right"):
            for hand in hands:
                if hand.handedness.lower() == wanted:
                    return hand
        # auto: prefer the right hand, otherwise whatever is visible
        for hand in hands:
            if hand.handedness.lower() == "right":
                return hand
        return hands[0]

    def _hold_for(self, key: str, gesture: Gesture, t_ms: float) -> float:
        detector = self._holds.get(key)
        if detector is None:
            detector = HoldDetector(0.0)
            self._holds[key] = detector
        detector.update(gesture, t_ms)
        return detector.held_for(t_ms)

    def _emit_mode(self, new_mode: str) -> None:
        if new_mode == self.mode:
            return
        self.mode = new_mode
        if new_mode != MODE_DRAW and self._pen_down:
            self._pen_down = False
            self.canvas.end()
        self._scroll_anchor = None
        self._scroll_acc = 0.0

    # -- main step ---------------------------------------------------------
    def step(self, hands: Sequence[lm.Hand], t_ms: float) -> List[Action]:
        actions: List[Action] = []
        hands = list(hands or [])
        self.hand_count = len(hands)

        if not hands:
            if self._pen_down:
                self._pen_down = False
                self.canvas.end()
                actions.append(Action("pen_up"))
            self._holds.clear()
            self._scroll_anchor = None
            self._scroll_acc = 0.0
            self._fx.reset()
            self._fy.reset()
            self._primary_key = None
            self.gesture = Gesture.NONE
            self.gestures = {}
            return actions

        primary = self.select_primary(hands)
        self.gestures = {hand.key: classify(hand, self.cfg) for hand in hands}
        if primary is not None:
            self.gesture = self.gestures[primary.key]
        if primary is not None and self._primary_key != primary.key:
            self._fx.reset()
            self._fy.reset()
            self._primary_key = primary.key

        # 1. Mode changes can come from either hand: with two hands the second
        #    hand can switch modes while the first keeps drawing.
        mode_change = self._resolve_mode_change(hands, t_ms)
        if mode_change is not None:
            self._emit_mode(mode_change)
            actions.append(Action("mode", {"mode": self.mode}))

        # 2. Commands fire from either hand, in pointer and draw modes. The
        #    command only becomes "ready" once the gesture has been held long
        #    enough, so the rising edge is the moment the key should be sent.
        if self.mode in (MODE_POINTER, MODE_DRAW):
            ready = False
            for key, gesture in self.gestures.items():
                if gesture == Gesture.THUMB_UP and self._hold_for(key, gesture, t_ms) >= self.hold_ms(
                    "thumb_up", 500
                ):
                    ready = True
                    break
            if self._command.update(ready, t_ms):
                name = str(self.cfg.get("commands.thumb_up", "") or "")
                if name:
                    actions.append(Action("key", {"key": name}))

        if primary is None:
            return actions

        gesture = self.gestures[primary.key]

        # 3. Per-mode behaviour of the primary hand.
        if self.mode == MODE_POINTER:
            actions.extend(self._pointer_actions(primary, gesture, t_ms))
            if self._pen_down:
                self._pen_down = False
                self.canvas.end()
                actions.append(Action("pen_up"))
        elif self.mode == MODE_DRAW:
            actions.extend(self._draw_actions(primary, gesture, t_ms))
        else:  # paused
            if self._pen_down:
                self._pen_down = False
                self.canvas.end()
                actions.append(Action("pen_up"))
            self.cursor = None

        return actions

    # -- mode -------------------------------------------------------------
    def _resolve_mode_change(self, hands: Sequence[lm.Hand], t_ms: float) -> Optional[str]:
        hold_open = self.hold_ms("open_palm", 400)
        hold_fist = self.hold_ms("fist", 600)

        target: Optional[str] = None
        for hand in hands:
            gesture = self.gestures.get(hand.key, Gesture.NONE)
            held = self._hold_for(hand.key, gesture, t_ms)
            if self.mode == MODE_POINTER:
                if gesture == Gesture.OPEN_PALM and held >= hold_open:
                    target = MODE_DRAW
                elif gesture == Gesture.FIST and held >= hold_fist:
                    target = MODE_PAUSED
            elif self.mode == MODE_DRAW:
                if gesture == Gesture.FIST and held >= hold_fist:
                    target = MODE_POINTER
            elif self.mode == MODE_PAUSED:
                if gesture == Gesture.OPEN_PALM and held >= hold_open:
                    target = MODE_POINTER
            if target is not None:
                break

        if not self._mode_switch.update(target is not None, t_ms):
            return None
        return target

    # -- pointer mode ------------------------------------------------------
    def _pointer_actions(self, hand: lm.Hand, gesture: Gesture, t_ms: float) -> List[Action]:
        actions: List[Action] = []

        if gesture == Gesture.INDEX_ONLY:
            point = hand.tip
            sx = self._fx(float(point[0]), t_ms)
            sy = self._fy(float(point[1]), t_ms)
            px, py = map_to_screen(sx, sy, self.screen, self.margin, self.mirror)
            if self.cursor != (px, py):
                self.cursor = (px, py)
                actions.append(Action("move", {"x": px, "y": py}))
            self._scroll_anchor = None
            self._scroll_acc = 0.0
        elif gesture == Gesture.TWO_FINGER:
            anchor = float(hand.palm_center[1])
            if self._scroll_anchor is not None:
                delta = anchor - self._scroll_anchor
                deadzone = float(self.cfg.get("gestures.scroll.deadzone", 0.012))
                if abs(delta) >= deadzone:
                    gain = float(self.cfg.get("gestures.scroll.gain", 400.0))
                    self._scroll_acc += -delta * gain
                    step = int(self._scroll_acc)
                    if step:
                        limit = int(self.cfg.get("gestures.scroll.max_step", 8))
                        step = max(-limit, min(limit, step))
                        self._scroll_acc -= step
                        actions.append(Action("scroll", {"dy": step}))
            self._scroll_anchor = anchor
        else:
            self._scroll_anchor = None
            self._scroll_acc = 0.0

        if self._click.update(gesture == Gesture.PINCH, t_ms):
            actions.append(Action("click"))
        return actions

    # -- draw mode ---------------------------------------------------------
    def _draw_actions(self, hand: lm.Hand, gesture: Gesture, t_ms: float) -> List[Action]:
        actions: List[Action] = []

        if gesture == Gesture.INDEX_ONLY:
            point = hand.tip
            sx = self._fx(float(point[0]), t_ms)
            sy = self._fy(float(point[1]), t_ms)
            px, py = map_to_screen(sx, sy, self.screen, self.margin, self.mirror)
            self.cursor = (px, py)
            if not self._pen_down:
                self._pen_down = True
                self.canvas.begin((px, py))
                actions.append(Action("pen_down", {"x": px, "y": py}))
            else:
                self.canvas.extend((px, py))
                actions.append(Action("pen_move", {"x": px, "y": py}))
        else:
            if self._pen_down:
                self._pen_down = False
                self.canvas.end()
                actions.append(Action("pen_up"))

        if self._undo.update(gesture == Gesture.PINCH, t_ms):
            removed = self.canvas.undo()
            actions.append(Action("undo", {"removed": removed}))
        return actions

    # -- introspection -----------------------------------------------------
    def state(self) -> EngineState:
        return EngineState(
            mode=self.mode,
            gesture=self.gesture,
            gestures=dict(self.gestures),
            cursor=self.cursor,
            hand_count=self.hand_count,
        )

    def keyboard(self, key: str) -> List[Action]:
        """Shortcuts handled by the app itself, kept here so they are testable."""
        key = key.lower()
        if key == "d":
            self._emit_mode(MODE_DRAW if self.mode != MODE_DRAW else MODE_POINTER)
            return [Action("mode", {"mode": self.mode})]
        if key == "p":
            self._emit_mode(MODE_PAUSED if self.mode != MODE_PAUSED else MODE_POINTER)
            return [Action("mode", {"mode": self.mode})]
        if key == "c":
            self.canvas.clear()
            return [Action("clear")]
        return []
