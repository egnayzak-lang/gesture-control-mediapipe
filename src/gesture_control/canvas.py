"""Ink for screen drawing: strokes, undo and rendering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

Point = Tuple[int, int]


@dataclass
class Stroke:
    points: List[Point] = field(default_factory=list)

    def add(self, point: Point) -> None:
        if not self.points or point != self.points[-1]:
            self.points.append(point)

    @property
    def is_empty(self) -> bool:
        return len(self.points) < 2

    def bounds(self) -> Tuple[int, int, int, int]:
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return min(xs), min(ys), max(xs), max(ys)


class Canvas:
    """A stack of strokes with an optional stroke in progress."""

    def __init__(self, max_strokes: int = 200):
        self.max_strokes = int(max_strokes)
        self.strokes: List[Stroke] = []
        self.current: Optional[Stroke] = None

    # -- editing -----------------------------------------------------------
    def begin(self, point: Point) -> None:
        self.current = Stroke([point])

    def extend(self, point: Point) -> None:
        if self.current is None:
            self.begin(point)
        else:
            self.current.add(point)

    def end(self) -> Optional[Stroke]:
        stroke = self.current
        self.current = None
        if stroke is not None and not stroke.is_empty:
            self.strokes.append(stroke)
            if len(self.strokes) > self.max_strokes:
                self.strokes.pop(0)
            return stroke
        return None

    def undo(self) -> bool:
        self.current = None
        if self.strokes:
            self.strokes.pop()
            return True
        return False

    def clear(self) -> None:
        self.strokes.clear()
        self.current = None

    @property
    def is_empty(self) -> bool:
        return not self.strokes and self.current is None

    @property
    def point_count(self) -> int:
        total = sum(len(s.points) for s in self.strokes)
        if self.current is not None:
            total += len(self.current.points)
        return total

    # -- rendering ---------------------------------------------------------
    def render(
        self,
        image: np.ndarray,
        color: Sequence[int] = (60, 220, 60),
        thickness: int = 4,
        scale: Sequence[float] = (1.0, 1.0),
    ) -> np.ndarray:
        """Draw the ink onto ``image``.

        Stroke points are in screen pixels, so ``scale`` converts them for a
        preview frame that is smaller than the screen.
        """
        for stroke in self.strokes:
            self._draw_stroke(image, stroke, color, thickness, scale)
        if self.current is not None:
            self._draw_stroke(image, self.current, color, thickness, scale)
        return image

    @staticmethod
    def _draw_stroke(
        image: np.ndarray,
        stroke: Stroke,
        color: Sequence[int],
        thickness: int,
        scale: Sequence[float] = (1.0, 1.0),
    ) -> None:
        import cv2

        points = [(int(x * scale[0]), int(y * scale[1])) for x, y in stroke.points]
        pts = np.asarray(points, dtype=np.int32).reshape(-1, 1, 2)
        if len(points) == 1:
            cv2.circle(image, points[0], max(1, thickness // 2), tuple(int(c) for c in color), -1)
        else:
            cv2.polylines(image, [pts], False, tuple(int(c) for c in color), thickness, cv2.LINE_AA)

    def to_dict(self) -> dict:
        return {
            "strokes": [[list(p) for p in s.points] for s in self.strokes],
            "in_progress": [list(p) for p in self.current.points] if self.current else [],
        }
