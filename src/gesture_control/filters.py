"""Time-based filters: smoothing, hold detection and edge triggers.

All of them take a timestamp in milliseconds instead of a frame counter, so the
behaviour does not change when the frame rate does.
"""

from __future__ import annotations

import math
from typing import Hashable, Optional


class OneEuroFilter:
    """1 euro filter: smooth when slow, responsive when fast.

    Based on Casiez, Roussel and Vogel, "1e Filter: A Simple Speed-based
    Low-pass Filter for Noisy Input in Interactive Systems" (CHI 2012).
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.02, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def __call__(self, x: float, t_ms: float) -> float:
        if self._t_prev is None or self._x_prev is None:
            self._t_prev = t_ms
            self._x_prev = float(x)
            return float(x)
        dt = max((t_ms - self._t_prev) / 1000.0, 1e-4)
        dx = (float(x) - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * float(x) + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t_ms
        return x_hat


class HoldDetector:
    """True once the same label has been held for ``hold_ms``.

    A different label restarts the timer, which is what makes "hold an open
    palm for 400 ms" different from "wave an open palm past the camera".
    """

    def __init__(self, hold_ms: float):
        self.hold_ms = float(hold_ms)
        self._label: Optional[Hashable] = None
        self._since_ms: Optional[float] = None

    def reset(self) -> None:
        self._label = None
        self._since_ms = None

    def update(self, label: Hashable, t_ms: float) -> bool:
        if label != self._label:
            self._label = label
            self._since_ms = t_ms
            return self.hold_ms <= 0
        if self._since_ms is None:
            self._since_ms = t_ms
        return (t_ms - self._since_ms) >= self.hold_ms

    def held_for(self, t_ms: float) -> float:
        if self._since_ms is None:
            return 0.0
        return t_ms - self._since_ms


class EdgeTrigger:
    """Fires once when its input turns true, then waits for a release.

    ``cooldown_ms`` also blocks a re-fire, so a shaky pinch cannot produce a
    burst of clicks.
    """

    def __init__(self, cooldown_ms: float = 0.0):
        self.cooldown_ms = float(cooldown_ms)
        self._active = False
        self._last_fire_ms: Optional[float] = None

    def reset(self) -> None:
        self._active = False
        self._last_fire_ms = None

    def update(self, active: bool, t_ms: float) -> bool:
        fired = False
        if active and not self._active:
            if self._last_fire_ms is None or (t_ms - self._last_fire_ms) >= self.cooldown_ms:
                fired = True
                self._last_fire_ms = t_ms
        self._active = bool(active)
        return fired
