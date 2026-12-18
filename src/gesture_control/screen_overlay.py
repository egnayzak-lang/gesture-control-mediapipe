"""A transparent, click-through window for drawing on the real screen.

The camera preview shows the ink too, but this is what makes "draw on the
screen" mean the actual desktop: a full-screen topmost window with a
transparent background and every mouse event passed through to whatever is
underneath.

Windows uses ``-transparentcolor`` plus the ``WS_EX_TRANSPARENT`` extended
window style for click-through; macOS falls back to a translucent window.
This module needs a display, so it is the one part of the project that could
not be exercised on the headless machine it was built on.
"""

from __future__ import annotations

import sys
from typing import List, Optional

from .canvas import Canvas
from .pointer import ScreenSize


class ScreenOverlay:
    def __init__(self, screen: ScreenSize, color: str = "#33dd33", thickness: int = 4):
        import tkinter as tk  # noqa: PLC0415 - optional dependency

        self._tk = tk
        self.color = color
        self.thickness = int(thickness)
        self.root = tk.Tk()
        self.root.title("gesture-control overlay")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.geometry(f"{screen.width}x{screen.height}+0+0")

        key_color = "#ff00ff"
        try:
            self.root.attributes("-transparentcolor", key_color)
            background = key_color
        except tk.TclError:  # macOS and anything without a colour key
            self.root.attributes("-alpha", 0.35)
            background = "black"

        self.canvas = tk.Canvas(self.root, bg=background, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self._make_click_through()
        self._drawn: List[int] = []

    def _make_click_through(self) -> None:
        if sys.platform != "win32":
            return
        try:
            import ctypes  # noqa: PLC0415

            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            styles = ctypes.windll.user32.GetWindowLongW(hwnd, -20)
            ctypes.windll.user32.SetWindowLongW(hwnd, -20, styles | 0x00000020 | 0x00080000)
        except Exception:  # pragma: no cover - depends on the Windows build
            pass

    def update(self, canvas: Canvas) -> None:
        for item in self._drawn:
            self.canvas.delete(item)
        self._drawn.clear()
        strokes = list(canvas.strokes)
        if canvas.current is not None:
            strokes.append(canvas.current)
        for stroke in strokes:
            if len(stroke.points) < 2:
                continue
            flat = [coordinate for point in stroke.points for coordinate in point]
            self._drawn.append(
                self.canvas.create_line(*flat, fill=self.color, width=self.thickness, capstyle="round", smooth=True)
            )
        self.pump()

    def pump(self) -> None:
        try:
            self.root.update_idletasks()
            self.root.update()
        except Exception:
            self.close()

    def close(self) -> None:
        try:
            self.root.destroy()
        except Exception:
            pass


def try_create(screen: ScreenSize) -> Optional[ScreenOverlay]:
    """Build the overlay, or return None when there is no display for it."""
    try:
        return ScreenOverlay(screen)
    except Exception as error:  # no tkinter, no display, or no window manager
        print(f"screen overlay disabled: {error}", file=sys.stderr)
        return None
