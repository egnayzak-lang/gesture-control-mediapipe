import pytest

from gesture_control.config import Config
from gesture_control.gestures import Gesture, classify, features
from gesture_control.synthetic import make_hand

ALL_GESTURES = [
    Gesture.OPEN_PALM,
    Gesture.FIST,
    Gesture.INDEX_ONLY,
    Gesture.TWO_FINGER,
    Gesture.THUMB_UP,
    Gesture.PINCH,
    Gesture.NONE,
]


@pytest.mark.parametrize("gesture", ALL_GESTURES)
def test_every_gesture_is_classified_from_its_pose(gesture):
    cfg = Config.load("configs/config.yaml")
    assert classify(make_hand(gesture), cfg) == gesture


@pytest.mark.parametrize("gesture", ALL_GESTURES)
@pytest.mark.parametrize("rotation", [-30, -10, 0, 15, 30])
def test_classification_survives_hand_rotation(gesture, rotation):
    cfg = Config.load("configs/config.yaml")
    assert classify(make_hand(gesture, rotation_deg=rotation), cfg) == gesture


@pytest.mark.parametrize("gesture", ALL_GESTURES)
@pytest.mark.parametrize("scale", [0.12, 0.2, 0.35, 0.5])
def test_classification_is_scale_invariant(gesture, scale):
    """Thresholds are relative to palm size, so distance from the camera must not matter."""
    cfg = Config.load("configs/config.yaml")
    assert classify(make_hand(gesture, scale=scale), cfg) == gesture


def test_features_report_the_numbers_the_classifier_used():
    cfg = Config.load("configs/config.yaml")
    data = features(make_hand("pinch"), cfg).as_dict()
    assert data["pinch_ratio"] < 0.05
    assert data["extended"] >= 1
    assert set(data["fingers"]) == {"index", "middle", "ring", "pinky"}


def test_a_closed_hand_is_not_mistaken_for_a_pinch():
    """The thumb rests on the folded fingers in a fist; that must stay a fist."""
    cfg = Config.load("configs/config.yaml")
    hand = make_hand("fist")
    assert features(hand, cfg).pinch_ratio < 0.42
    assert classify(hand, cfg) == Gesture.FIST


def test_pinch_threshold_comes_from_the_config():
    loose = Config({"gestures": {"pinch_ratio": 0.05}})
    assert classify(make_hand("index_only"), loose) == Gesture.INDEX_ONLY
    tight = Config({"gestures": {"pinch_ratio": 1.5}})
    assert classify(make_hand("index_only"), tight) == Gesture.PINCH


def test_open_palm_can_accept_three_fingers_when_configured():
    hand = make_hand("open_palm", curls={"pinky": 1.3})
    assert classify(hand, Config.load("configs/config.yaml")) == Gesture.NONE
    permissive = Config({"gestures": {"open_palm_min_fingers": 3}})
    assert classify(hand, permissive) == Gesture.OPEN_PALM


def test_gesture_labels_are_human_readable():
    assert Gesture.OPEN_PALM.label == "open palm"
    assert Gesture.NONE.label == "no gesture"
