import sys

from gesture_control.actions import MockBackend, apply_actions
from gesture_control.engine import Action


def test_mock_backend_records_actions():
    backend = MockBackend()
    apply_actions(
        [
            Action("move", {"x": 10, "y": 20}),
            Action("click"),
            Action("scroll", {"dy": -3}),
            Action("key", {"key": "enter"}),
        ],
        backend,
    )
    assert backend.moves == [(10, 20)]
    assert backend.clicks == 1
    assert backend.scrolls == [-3]
    assert backend.keys == ["enter"]
    assert backend.counts()["moves"] == 1


def test_drawing_actions_never_reach_the_desktop_backend():
    backend = MockBackend()
    apply_actions(
        [
            Action("pen_down", {"x": 1, "y": 2}),
            Action("pen_move", {"x": 3, "y": 4}),
            Action("pen_up"),
            Action("undo", {"removed": True}),
            Action("mode", {"mode": "draw"}),
            Action("clear"),
        ],
        backend,
    )
    assert backend.counts() == {"moves": 0, "clicks": 0, "scroll_events": 0, "keys": 0}


def test_pyautogui_is_not_imported_at_module_import():
    """The desktop backend must stay lazy: it cannot import without a display."""
    import gesture_control.actions  # noqa: F401

    assert "pyautogui" not in sys.modules


def test_action_string_is_readable():
    assert str(Action("move", {"x": 5, "y": 6})) == "move(x=5, y=6)"
    assert str(Action("click")) == "click"
