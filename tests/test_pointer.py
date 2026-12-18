import pytest

from gesture_control.pointer import ScreenSize, map_to_screen

SCREEN = ScreenSize(1920, 1080)


def test_centre_maps_to_the_centre_of_the_screen():
    assert map_to_screen(0.5, 0.5, SCREEN) == (960, 540)


def test_mirroring_flips_the_horizontal_axis():
    left, _ = map_to_screen(0.1, 0.5, SCREEN, mirror=True)
    right, _ = map_to_screen(0.9, 0.5, SCREEN, mirror=True)
    assert left > right


def test_without_mirroring_the_axes_follow_the_camera():
    assert map_to_screen(0.1, 0.5, SCREEN, mirror=False)[0] < map_to_screen(0.9, 0.5, SCREEN, mirror=False)[0]


def test_values_outside_the_active_area_are_clamped_not_extrapolated():
    assert map_to_screen(0.0, 0.0, SCREEN) == (1919, 0)
    assert map_to_screen(1.0, 1.0, SCREEN) == (0, 1079)


def test_margin_keeps_the_edges_reachable():
    x, y = map_to_screen(0.15, 0.15, SCREEN)
    assert (x, y) == (1919, 0)


def test_zero_margin_spans_the_whole_frame():
    assert map_to_screen(0.0, 0.0, SCREEN, margin=0.0, mirror=False) == (0, 0)
    assert map_to_screen(1.0, 1.0, SCREEN, margin=0.0, mirror=False) == (1919, 1079)


def test_an_absurd_margin_is_clamped():
    assert 0 <= map_to_screen(0.5, 0.5, SCREEN, margin=0.9)[0] <= 1919


def test_result_is_integer_pixels():
    x, y = map_to_screen(0.33, 0.66, ScreenSize(800, 600))
    assert isinstance(x, int) and isinstance(y, int)
