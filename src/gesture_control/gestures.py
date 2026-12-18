"""Static gesture classification from hand landmarks.

A gesture is a *shape of one hand*. What a gesture does depends on the mode
(see :mod:`gesture_control.engine`); this module only answers "what shape is
this hand making right now", which keeps the mapping table and the geometry
independent.

Classification order matters: a fist with the thumb tucked in would otherwise
look like a pinch (thumb tip close to the index tip), so the closed shapes are
tested before the pinch.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict

import numpy as np

from . import landmarks as lm
from .config import Config


class Gesture(str, Enum):
    NONE = "none"
    FIST = "fist"
    THUMB_UP = "thumb_up"
    PINCH = "pinch"
    INDEX_ONLY = "index_only"
    TWO_FINGER = "two_finger"
    OPEN_PALM = "open_palm"

    @property
    def label(self) -> str:
        return GESTURE_LABELS[self]


GESTURE_LABELS: Dict[Gesture, str] = {
    Gesture.NONE: "no gesture",
    Gesture.FIST: "fist",
    Gesture.THUMB_UP: "thumb up",
    Gesture.PINCH: "pinch",
    Gesture.INDEX_ONLY: "index finger",
    Gesture.TWO_FINGER: "two fingers",
    Gesture.OPEN_PALM: "open palm",
}


@dataclass(frozen=True)
class HandFeatures:
    """Everything the classifier looked at, kept for logs and debugging."""

    fingers: Dict[str, bool]
    extended: int
    thumb_angle: float
    thumb_extended: bool
    pinch_ratio: float
    thumb_up_offset: float
    hand_scale: float

    def as_dict(self) -> Dict[str, object]:
        return {
            "fingers": dict(self.fingers),
            "extended": self.extended,
            "thumb_angle": round(self.thumb_angle, 1),
            "thumb_extended": self.thumb_extended,
            "pinch_ratio": round(self.pinch_ratio, 3),
            "thumb_up_offset": round(self.thumb_up_offset, 2),
        }


def features(hand: lm.Hand, cfg: Config) -> HandFeatures:
    points = hand.landmarks
    min_angle = float(cfg.get("gestures.finger_extended_angle", 150.0))
    thumb_min_angle = float(cfg.get("gestures.thumb_extended_angle", 150.0))

    states = lm.finger_states(points, min_angle)
    return HandFeatures(
        fingers=states,
        extended=sum(states.values()),
        thumb_angle=lm.thumb_angle(points),
        thumb_extended=lm.thumb_extended(points, thumb_min_angle),
        pinch_ratio=lm.pinch_ratio(points),
        thumb_up_offset=lm.vertical_offset(points, lm.THUMB_MCP, lm.THUMB_TIP),
        hand_scale=lm.hand_scale(points),
    )


def classify(hand: lm.Hand, cfg: Config) -> Gesture:
    """Return the static gesture the hand is making."""
    if np.asarray(hand.landmarks).shape[0] != 21:
        return Gesture.NONE

    f = features(hand, cfg)
    fingers = f.fingers
    index, middle, ring, pinky = (
        fingers["index"],
        fingers["middle"],
        fingers["ring"],
        fingers["pinky"],
    )
    no_fingers = not any((index, middle, ring, pinky))

    # 1. Thumb up: thumb straight and clearly pointing up, fingers folded. This
    #    is tested before the fist because the fingers look the same in both.
    if no_fingers and f.thumb_extended and f.thumb_up_offset >= float(
        cfg.get("gestures.thumb_up_min_offset", 0.30)
    ):
        return Gesture.THUMB_UP

    # 2. Pinch: thumb tip and index tip together on a hand that is not closed.
    #    A fist also brings the thumb tip close to the folded index finger, so
    #    the "not closed" part is what separates the two: pinch with the other
    #    fingers relaxed, which is how the gesture is made in practice.
    if f.pinch_ratio <= float(cfg.get("gestures.pinch_ratio", 0.42)) and not no_fingers:
        return Gesture.PINCH

    # 3. Closed hand: no finger extended, thumb tucked or lying along the
    #    fingers. This is the fallback for a closed shape.
    if no_fingers:
        return Gesture.FIST

    # 4. Pointing: index out, everything else in.
    if index and not (middle or ring or pinky):
        return Gesture.INDEX_ONLY

    # 5. Two fingers out (index + middle), ring and pinky in.
    if index and middle and not (ring or pinky):
        return Gesture.TWO_FINGER

    # 6. Open palm.
    if f.extended >= int(cfg.get("gestures.open_palm_min_fingers", 4)):
        return Gesture.OPEN_PALM

    return Gesture.NONE
