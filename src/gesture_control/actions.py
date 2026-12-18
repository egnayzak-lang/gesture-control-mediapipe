"""Where actions end up: the real desktop, or a recording backend.

The engine never touches the operating system. It returns actions and one of
the backends below performs them, which is what makes the whole pipeline
runnable (and testable) without a display.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from .engine import Action


@dataclass
class MockBackend:
    """Records actions instead of performing them."""

    moves: List[tuple] = field(default_factory=list)
    clicks: int = 0
    scrolls: List[int] = field(default_factory=list)
    keys: List[str] = field(default_factory=list)
    log: List[str] = field(default_factory=list)

    def move_to(self, x: int, y: int) -> None:
        self.moves.append((x, y))
        self.log.append(f"move {x},{y}")

    def click(self) -> None:
        self.clicks += 1
        self.log.append("click")

    def scroll(self, dy: int) -> None:
        self.scrolls.append(dy)
        self.log.append(f"scroll {dy}")

    def key(self, name: str) -> None:
        self.keys.append(name)
        self.log.append(f"key {name}")

    def counts(self) -> Dict[str, int]:
        return {
            "moves": len(self.moves),
            "clicks": self.clicks,
            "scroll_events": len(self.scrolls),
            "keys": len(self.keys),
        }


class PyAutoGUIBackend:
    """Drives the real mouse and keyboard.

    ``pyautogui`` is imported lazily: it fails on a machine without a display,
    and this project has to stay importable and testable there. Its fail-safe
    is left on, so slamming the mouse into a screen corner stops the app
    instead of fighting the user for control.
    """

    def __init__(self, pause: float = 0.0, fail_safe: bool = True):
        import pyautogui  # noqa: PLC0415 - deliberate lazy import

        self._gui = pyautogui
        self._gui.PAUSE = pause
        self._gui.FAILSAFE = fail_safe

    def move_to(self, x: int, y: int) -> None:
        self._gui.moveTo(int(x), int(y), duration=0)

    def click(self) -> None:
        self._gui.click()

    def scroll(self, dy: int) -> None:
        self._gui.scroll(int(dy))

    def key(self, name: str) -> None:
        self._gui.press(name)


def apply_actions(actions: Sequence[Action], backend) -> None:
    """Perform every action, ignoring the ones that only affect our own UI."""
    for action in actions:
        if action.kind == "move":
            backend.move_to(int(action.data["x"]), int(action.data["y"]))
        elif action.kind == "click":
            backend.click()
        elif action.kind == "scroll":
            backend.scroll(int(action.data["dy"]))
        elif action.kind == "key":
            backend.key(str(action.data["key"]))
        # pen_down / pen_move / pen_up / undo / mode / clear are drawn by the
        # overlay and kept in the engine's canvas, not sent to the desktop.
