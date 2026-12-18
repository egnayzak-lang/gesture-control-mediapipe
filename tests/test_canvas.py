import numpy as np

from gesture_control.canvas import Canvas


def test_a_stroke_needs_at_least_two_points():
    canvas = Canvas()
    canvas.begin((10, 10))
    assert canvas.end() is None
    assert canvas.strokes == []


def test_strokes_are_kept_in_order():
    canvas = Canvas()
    canvas.begin((0, 0))
    canvas.extend((5, 5))
    canvas.end()
    canvas.begin((9, 9))
    canvas.extend((12, 12))
    canvas.end()
    assert len(canvas.strokes) == 2
    assert canvas.strokes[0].points[0] == (0, 0)
    assert canvas.strokes[1].points[0] == (9, 9)


def test_repeated_points_are_ignored():
    canvas = Canvas()
    canvas.begin((0, 0))
    canvas.extend((0, 0))
    canvas.extend((1, 1))
    canvas.end()
    assert canvas.strokes[0].points == [(0, 0), (1, 1)]


def test_undo_removes_the_last_stroke():
    canvas = Canvas()
    canvas.begin((0, 0))
    canvas.extend((1, 1))
    canvas.end()
    assert canvas.undo() is True
    assert canvas.strokes == []
    assert canvas.undo() is False


def test_clear_empties_everything():
    canvas = Canvas()
    canvas.begin((0, 0))
    canvas.extend((1, 1))
    canvas.end()
    canvas.begin((5, 5))
    canvas.clear()
    assert canvas.is_empty
    assert canvas.point_count == 0


def test_point_count_includes_the_stroke_in_progress():
    canvas = Canvas()
    canvas.begin((0, 0))
    canvas.extend((1, 1))
    assert canvas.point_count == 2


def test_old_strokes_are_dropped_past_the_limit():
    canvas = Canvas(max_strokes=2)
    for index in range(4):
        canvas.begin((index, index))
        canvas.extend((index + 1, index + 1))
        canvas.end()
    assert len(canvas.strokes) == 2


def test_render_draws_on_the_image():
    canvas = Canvas()
    canvas.begin((10, 10))
    canvas.extend((60, 60))
    canvas.end()
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    canvas.render(image, color=(0, 255, 0), thickness=3)
    assert image.sum() > 0


def test_render_can_scale_screen_points_into_a_smaller_frame():
    canvas = Canvas()
    canvas.begin((0, 0))
    canvas.extend((1920, 1080))
    canvas.end()
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    canvas.render(image, color=(0, 255, 0), thickness=3, scale=(640 / 1920, 360 / 1080))
    assert image[:, :, 1].max() > 0
    assert image[359, 639, 1] > 0


def test_bounds_cover_the_stroke():
    canvas = Canvas()
    canvas.begin((5, 7))
    canvas.extend((20, 30))
    canvas.end()
    assert canvas.strokes[0].bounds() == (5, 7, 20, 30)


def test_to_dict_round_trips_points():
    canvas = Canvas()
    canvas.begin((1, 2))
    canvas.extend((3, 4))
    canvas.end()
    assert canvas.to_dict()["strokes"] == [[[1, 2], [3, 4]]]
