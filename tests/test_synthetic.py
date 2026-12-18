import numpy as np

from gesture_control.landmarks import hand_scale
from gesture_control.sources import SyntheticSource, demo_sequence
from gesture_control.synthetic import make_hand, make_two_hands


def test_a_synthetic_hand_has_21_points():
    hand = make_hand("open_palm")
    assert hand.landmarks.shape == (21, 3)


def test_landmarks_are_normalized_and_inside_the_frame():
    hand = make_hand("open_palm", center=(0.5, 0.85), scale=0.28)
    assert np.all(hand.landmarks[:, :2] > -0.2)
    assert np.all(hand.landmarks[:, :2] < 1.2)


def test_hand_size_scales_with_the_scale_parameter():
    small = hand_scale(make_hand("open_palm", scale=0.2).landmarks)
    large = hand_scale(make_hand("open_palm", scale=0.4).landmarks)
    assert large > small * 1.8


def test_two_hands_have_distinct_handedness():
    left, right = make_two_hands("open_palm", "index_only")
    assert (left.handedness, right.handedness) == ("Left", "Right")


def test_demo_sequence_covers_both_hands():
    frames = demo_sequence(30)
    handedness = {hand.handedness for _t, hands in frames for hand in hands}
    assert handedness == {"Right", "Left"}
    assert len(frames) > 200


def test_synthetic_source_streams_frames_and_stops():
    source = SyntheticSource(fps=30, width=320, height=180)
    frame, timestamp, hands = source.read()
    assert frame.shape == (180, 320, 3)
    assert timestamp == 0
    assert hands and len(hands[0].landmarks) == 21
    count = 1
    while source.read()[0] is not None:
        count += 1
    assert count == len(demo_sequence(30))
