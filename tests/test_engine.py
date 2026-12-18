"""End-to-end tests of the gesture map and the mode machine.

These run the real engine on synthetic hands, so they cover everything except
camera capture, the MediaPipe model and the operating system side of the
actions.
"""

import pytest

from gesture_control.config import Config
from gesture_control.engine import MODE_DRAW, MODE_PAUSED, MODE_POINTER, GestureEngine
from gesture_control.gestures import Gesture
from gesture_control.pointer import ScreenSize
from gesture_control.synthetic import make_hand, make_two_hands

SCREEN = ScreenSize(1920, 1080)
DT = 33


def engine(start_mode=None) -> GestureEngine:
    return GestureEngine(Config.load("configs/config.yaml"), SCREEN, start_mode=start_mode)


def kinds(actions):
    return [action.kind for action in actions]


def hold(engine_, gesture, t0, duration_ms, dt=DT, handedness="Right"):
    """Feed frames of one gesture for ``duration_ms`` and return the actions."""
    collected = []
    t = t0
    while t <= t0 + duration_ms:
        collected.extend(engine_.step([make_hand(gesture, handedness=handedness)], t))
        t += dt
    return collected


def test_index_finger_moves_the_cursor():
    engine_ = engine()
    actions = engine_.step([make_hand("index_only")], 0)
    assert "move" in kinds(actions)
    assert engine_.cursor is not None


def test_holding_still_does_not_repeat_move_events():
    engine_ = engine()
    hand = make_hand("index_only")
    engine_.step([hand], 0)
    assert "move" not in kinds(engine_.step([hand], DT))


def test_moving_the_hand_emits_new_positions():
    engine_ = engine()
    engine_.step([make_hand("index_only", center=(0.4, 0.8))], 0)
    first = engine_.cursor
    engine_.step([make_hand("index_only", center=(0.6, 0.8))], DT)
    assert engine_.cursor != first


def test_pinch_clicks_once_and_needs_a_release():
    engine_ = engine()
    assert "click" in kinds(engine_.step([make_hand("pinch")], 0))
    assert "click" not in kinds(engine_.step([make_hand("pinch")], DT))
    engine_.step([make_hand("index_only")], 400)  # release, past the click cooldown
    assert "click" in kinds(engine_.step([make_hand("pinch")], 450))


def test_two_fingers_scroll_when_the_hand_moves_up():
    engine_ = engine()
    actions = []
    for index in range(12):
        actions.extend(engine_.step([make_hand("two_finger", center=(0.5, 0.85 - index * 0.02))], index * DT))
    scrolls = [a.data["dy"] for a in actions if a.kind == "scroll"]
    assert scrolls and all(dy > 0 for dy in scrolls)


def test_open_palm_switches_to_draw_mode_only_after_the_hold_time():
    engine_ = engine()
    assert engine_.mode == MODE_POINTER
    actions = hold(engine_, "open_palm", 0, 500)
    assert engine_.mode == MODE_DRAW
    assert any(a.kind == "mode" and a.data["mode"] == MODE_DRAW for a in actions)


def test_open_palm_does_not_switch_immediately():
    engine_ = engine()
    engine_.step([make_hand("open_palm")], 0)
    engine_.step([make_hand("open_palm")], 200)
    assert engine_.mode == MODE_POINTER


def test_index_finger_draws_in_draw_mode():
    engine_ = engine(start_mode=MODE_DRAW)
    actions = []
    for index in range(6):
        actions.extend(engine_.step([make_hand("index_only", center=(0.3 + index * 0.05, 0.6))], index * DT))
    assert kinds(actions)[0] == "pen_down"
    assert kinds(actions).count("pen_move") >= 3
    assert len(engine_.canvas.strokes) == 0  # still the stroke in progress
    assert engine_.canvas.current is not None


def test_leaving_index_finger_ends_the_stroke():
    engine_ = engine(start_mode=MODE_DRAW)
    for index in range(4):
        engine_.step([make_hand("index_only", center=(0.3 + index * 0.05, 0.6))], index * DT)
    actions = engine_.step([make_hand("open_palm")], 5 * DT)
    assert "pen_up" in kinds(actions)
    assert len(engine_.canvas.strokes) == 1


def test_pinch_undoes_the_last_stroke_in_draw_mode():
    engine_ = engine(start_mode=MODE_DRAW)
    for index in range(4):
        engine_.step([make_hand("index_only", center=(0.3 + index * 0.05, 0.6))], index * DT)
    engine_.step([make_hand("open_palm")], 5 * DT)
    assert len(engine_.canvas.strokes) == 1
    actions = engine_.step([make_hand("pinch")], 6 * DT)
    assert "undo" in kinds(actions)
    assert len(engine_.canvas.strokes) == 0


def test_fist_returns_to_pointer_mode_from_draw():
    engine_ = engine(start_mode=MODE_DRAW)
    hold(engine_, "fist", 0, 700)
    assert engine_.mode == MODE_POINTER


def test_fist_pauses_control():
    engine_ = engine()
    hold(engine_, "fist", 0, 700)
    assert engine_.mode == MODE_PAUSED


def test_paused_mode_ignores_the_pointer():
    engine_ = engine()
    hold(engine_, "fist", 0, 700)
    actions = engine_.step([make_hand("index_only")], 800)
    assert "move" not in kinds(actions)
    assert engine_.cursor is None


def test_open_palm_resumes_from_pause():
    engine_ = engine()
    hold(engine_, "fist", 0, 700)
    assert engine_.mode == MODE_PAUSED
    hold(engine_, "open_palm", 800, 500)
    assert engine_.mode == MODE_POINTER


def test_thumb_up_presses_the_mapped_key_once():
    engine_ = engine()
    actions = hold(engine_, "thumb_up", 0, 900)
    keys = [a.data["key"] for a in actions if a.kind == "key"]
    assert keys == ["enter"]


def test_thumb_up_does_nothing_when_paused():
    engine_ = engine()
    hold(engine_, "fist", 0, 700)
    actions = hold(engine_, "thumb_up", 800, 900)
    assert "key" not in kinds(actions)


def test_second_hand_can_change_mode_while_the_first_draws():
    engine_ = engine()
    hands = make_two_hands("open_palm", "index_only")
    actions = []
    for index in range(20):
        actions.extend(engine_.step(hands, index * DT))
    assert engine_.mode == MODE_DRAW
    assert any(a.kind in ("pen_down", "pen_move") for a in actions)


def test_the_second_hand_does_not_move_the_cursor():
    """With both hands up, the right hand drives the pointer, not the left."""
    engine_ = engine()
    engine_.step(make_two_hands("index_only", "open_palm"), 0)
    assert engine_.cursor is None


def test_a_single_left_hand_still_works():
    """A left-handed user with only one hand up must not lose the pointer."""
    engine_ = engine()
    engine_.step([make_hand("index_only", handedness="Left")], 0)
    assert engine_.cursor is not None


def test_losing_the_hand_ends_the_stroke():
    engine_ = engine(start_mode=MODE_DRAW)
    engine_.step([make_hand("index_only")], 0)
    actions = engine_.step([], DT)
    assert "pen_up" in kinds(actions)


def test_state_reports_what_the_overlay_needs():
    engine_ = engine()
    engine_.step([make_hand("index_only")], 0)
    state = engine_.state()
    assert state.mode == MODE_POINTER
    assert state.gesture == Gesture.INDEX_ONLY
    assert state.hand_count == 1
    assert state.cursor is not None


def test_keyboard_shortcuts_toggle_modes_and_clear_the_canvas():
    engine_ = engine()
    engine_.keyboard("d")
    assert engine_.mode == MODE_DRAW
    engine_.keyboard("d")
    assert engine_.mode == MODE_POINTER
    engine_.keyboard("p")
    assert engine_.mode == MODE_PAUSED
    engine_.keyboard("c")
    assert engine_.canvas.is_empty
    assert engine_.keyboard("z") == []


def test_unknown_start_mode_is_rejected():
    with pytest.raises(ValueError):
        GestureEngine(Config(), SCREEN, start_mode="flying")


def test_primary_hand_preference_is_configurable():
    engine_ = GestureEngine(Config({"tracker": {"primary_hand": "left"}}), SCREEN)
    hands = make_two_hands("index_only", "open_palm")
    engine_.step(hands, 0)
    assert engine_.cursor is not None
