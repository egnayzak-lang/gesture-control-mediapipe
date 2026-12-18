import numpy as np

from gesture_control.canvas import Canvas
from gesture_control.config import Config
from gesture_control.engine import MODE_DRAW, MODE_PAUSED, MODE_POINTER, GestureEngine
from gesture_control.overlay import draw_legend, draw_skeleton, render
from gesture_control.pointer import ScreenSize
from gesture_control.synthetic import make_hand

SCREEN = ScreenSize(1280, 720)


def blank():
    return np.zeros((720, 1280, 3), dtype=np.uint8)


def test_render_draws_something_on_every_mode():
    for mode in (MODE_POINTER, MODE_DRAW, MODE_PAUSED):
        engine = GestureEngine(Config.load("configs/config.yaml"), SCREEN, start_mode=mode)
        hands = [make_hand("index_only")]
        engine.step(hands, 0)
        frame = render(blank(), hands, engine.state(), engine.canvas, 30.0, ["click"], screen=SCREEN)
        assert frame.shape == (720, 1280, 3)
        assert frame.sum() > 0


def test_skeleton_is_drawn_on_the_frame():
    frame = blank()
    draw_skeleton(frame, make_hand("open_palm"), color=(255, 255, 255))
    assert int(frame.sum()) > 0


def test_legend_marks_the_active_gesture_without_crashing():
    engine = GestureEngine(Config.load("configs/config.yaml"), SCREEN)
    engine.step([make_hand("pinch")], 0)
    frame = blank()
    draw_legend(frame, engine.state())
    assert frame.sum() > 0


def test_render_keeps_the_frame_shape_and_type():
    engine = GestureEngine(Config.load("configs/config.yaml"), SCREEN)
    frame = render(blank(), [], engine.state(), Canvas(), 30.0)
    assert frame.dtype == np.uint8
    assert frame.shape == (720, 1280, 3)
