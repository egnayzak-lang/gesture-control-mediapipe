import pytest

from gesture_control.filters import EdgeTrigger, HoldDetector, OneEuroFilter


def test_one_euro_filter_passes_the_first_sample_through():
    assert OneEuroFilter()._x_prev is None
    assert OneEuroFilter()(0.7, 0) == pytest.approx(0.7)


def test_one_euro_filter_smooths_a_jump():
    filter_ = OneEuroFilter(min_cutoff=0.5, beta=0.0)
    filter_(0.0, 0)
    smoothed = filter_(1.0, 33)
    assert 0.0 < smoothed < 1.0


def test_one_euro_filter_follows_a_steady_signal():
    filter_ = OneEuroFilter(min_cutoff=1.0, beta=0.05)
    value = 0.0
    for step in range(60):
        value = filter_(1.0, step * 16)
    assert value == pytest.approx(1.0, abs=1e-3)


def test_one_euro_filter_reset_forgets_history():
    filter_ = OneEuroFilter()
    filter_(0.2, 0)
    filter_.reset()
    assert filter_(0.9, 100) == pytest.approx(0.9)


def test_hold_detector_needs_the_full_hold_time():
    hold = HoldDetector(400)
    assert hold.update("open_palm", 0) is False
    assert hold.update("open_palm", 399) is False
    assert hold.update("open_palm", 400) is True


def test_hold_detector_restarts_when_the_label_changes():
    hold = HoldDetector(400)
    hold.update("open_palm", 0)
    hold.update("fist", 300)
    assert hold.update("open_palm", 500) is False
    assert hold.update("open_palm", 899) is False
    assert hold.update("open_palm", 900) is True


def test_hold_detector_reports_how_long_the_label_has_been_held():
    hold = HoldDetector(0)
    hold.update("fist", 1000)
    assert hold.held_for(1250) == pytest.approx(250)


def test_edge_trigger_fires_once_until_released():
    trigger = EdgeTrigger(0)
    assert trigger.update(True, 0) is True
    assert trigger.update(True, 50) is False
    assert trigger.update(False, 100) is False
    assert trigger.update(True, 150) is True


def test_edge_trigger_respects_its_cooldown():
    trigger = EdgeTrigger(300)
    assert trigger.update(True, 0) is True
    trigger.update(False, 50)
    assert trigger.update(True, 100) is False  # still inside the cooldown
    trigger.update(False, 200)
    assert trigger.update(True, 400) is True


def test_edge_trigger_never_fires_without_activation():
    trigger = EdgeTrigger(0)
    assert [trigger.update(False, t) for t in range(5)] == [False] * 5
