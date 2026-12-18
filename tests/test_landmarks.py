import numpy as np
import pytest

from gesture_control import landmarks as lm
from gesture_control.synthetic import make_hand


def test_hand_rejects_wrong_landmark_count():
    with pytest.raises(ValueError):
        lm.Hand(np.zeros((20, 3)))


def test_hand_accepts_two_dimensional_landmarks():
    hand = lm.Hand(np.zeros((21, 2)))
    assert hand.landmarks.shape == (21, 3)
    assert hand.point(lm.INDEX_TIP).shape == (3,)


def test_hand_key_uses_handedness():
    assert make_hand("open_palm", handedness="Left").key == "Left"


def test_joint_angle_of_straight_line_is_180():
    assert lm.joint_angle((0, 0), (1, 0), (2, 0)) == pytest.approx(180.0)


def test_joint_angle_of_right_angle_is_90():
    assert lm.joint_angle((0, 1), (0, 0), (1, 0)) == pytest.approx(90.0)


def test_joint_angle_with_coincident_points_is_180():
    assert lm.joint_angle((0, 0), (0, 0), (1, 1)) == pytest.approx(180.0)


def test_hand_scale_is_wrist_to_middle_mcp():
    points = np.zeros((21, 3))
    points[lm.WRIST] = (0.0, 0.0, 0.0)
    points[lm.MIDDLE_MCP] = (0.3, 0.4, 0.0)
    assert lm.hand_scale(points) == pytest.approx(0.5)


def test_hand_scale_never_returns_zero():
    assert lm.hand_scale(np.zeros((21, 3))) > 0


@pytest.mark.parametrize(
    "gesture, expected",
    [
        ("open_palm", {"index": True, "middle": True, "ring": True, "pinky": True}),
        ("fist", {"index": False, "middle": False, "ring": False, "pinky": False}),
        ("index_only", {"index": True, "middle": False, "ring": False, "pinky": False}),
        ("two_finger", {"index": True, "middle": True, "ring": False, "pinky": False}),
    ],
)
def test_finger_states_match_the_pose(gesture, expected):
    hand = make_hand(gesture)
    assert lm.finger_states(hand.landmarks) == expected


def test_straight_finger_has_a_large_curl_angle():
    hand = make_hand("index_only")
    assert lm.finger_curl_angle(hand.landmarks, "index") > 170
    assert lm.finger_curl_angle(hand.landmarks, "middle") < 150  # below the extended threshold


def test_pinch_brings_thumb_and_index_tips_together():
    assert lm.pinch_ratio(make_hand("pinch").landmarks) < 0.05
    assert lm.pinch_ratio(make_hand("open_palm").landmarks) > 0.5


def test_thumb_is_straight_in_thumbs_up_and_bent_in_a_fist():
    assert lm.thumb_extended(make_hand("thumb_up").landmarks)
    assert not lm.thumb_extended(make_hand("fist").landmarks)


def test_vertical_offset_is_positive_when_the_thumb_points_up():
    assert lm.vertical_offset(make_hand("thumb_up").landmarks, lm.THUMB_MCP, lm.THUMB_TIP) > 0.2
