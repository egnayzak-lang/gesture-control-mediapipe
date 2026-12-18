"""Mapping a fingertip in the camera frame onto the screen."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScreenSize:
    width: int
    height: int


def map_to_screen(
    nx: float,
    ny: float,
    screen: ScreenSize,
    margin: float = 0.15,
    mirror: bool = True,
) -> tuple[int, int]:
    """Map normalized camera coordinates to integer screen pixels.

    ``margin`` is the fraction of the camera frame at each edge that is treated
    as unreachable, so the corners of the screen stay reachable without the
    hand leaving the camera view. Values are clamped, never extrapolated.
    """
    margin = min(max(float(margin), 0.0), 0.45)
    x = 1.0 - float(nx) if mirror else float(nx)
    y = float(ny)

    span = 1.0 - 2.0 * margin
    u = (x - margin) / span if span > 0 else 0.5
    v = (y - margin) / span if span > 0 else 0.5
    u = min(max(u, 0.0), 1.0)
    v = min(max(v, 0.0), 1.0)

    px = int(round(u * (screen.width - 1)))
    py = int(round(v * (screen.height - 1)))
    return px, py
