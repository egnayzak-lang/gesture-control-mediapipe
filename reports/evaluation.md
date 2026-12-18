# Evaluation: what was actually run

This project was built on a headless Linux machine with **no camera and no
display**. Everything below was run here and the numbers are from those runs.
The list at the end says plainly what could not be tested.

Environment: Python 3.10, MediaPipe 1.5.0, OpenCV 5.1.0, NumPy 2.2.6, CPU only.

## 1. Automated tests

```
$ python -m pytest
170 passed
```

| File | Tests | What it covers |
|---|---|---|---|
| `tests/test_landmarks.py` | 16 | landmark validation, joint angles, palm-size normalisation, finger states, thumb straightness, pinch distance |
| `tests/test_gestures.py` | 75 | every gesture classified from its pose; the same under 5 rotations and 4 scales; fist not mistaken for a pinch; thresholds read from the config |
| `tests/test_filters.py` | 10 | 1 euro smoothing converges and follows, hold timers, edge triggers and cooldowns |
| `tests/test_pointer.py` | 8 | camera -> screen mapping, mirroring, margin, clamping, integer pixels |
| `tests/test_engine.py` | 24 | the whole gesture map: cursor moves, one click per pinch, scroll direction, open-palm and fist hold times, draw mode strokes, undo, pause and resume, thumb-up command, two hands at once, losing the hand mid-stroke, keyboard shortcuts |
| `tests/test_canvas.py` | 11 | strokes, undo, clear, limits, rendering, scaling screen points into a preview frame |
| `tests/test_actions.py` | 4 | the recording backend; drawing actions never reach the desktop; pyautogui stays a lazy import |
| `tests/test_overlay.py` | 4 | the overlay renders in every mode and keeps the frame shape |
| `tests/test_config.py` | 7 | defaults, partial overrides, missing file, and the config path the app defaults to |
| `tests/test_synthetic.py` | 6 | synthetic hands are 21 points, scale correctly, the demo sequence covers both hands |
| `tests/test_tracker.py` | 5 | the model loads, an empty frame returns no hands, timestamps stay monotonic, large frames are downscaled |

The engine tests drive the real engine with synthetic hands, so the gesture map
is covered end to end without a camera. The tracker tests skip themselves when
the model file is absent.

## 2. Real image through the real model

A real photograph of a hand (palm side away, filling the frame) was run through
MediaPipe and then through this project's own classifier, at the shipped
settings:

```
$ python scripts/check_image.py --image human_hand.jpg
1 hand(s) detected
  Left (score 0.96) -> open palm
    {'fingers': {'index': True, 'middle': True, 'ring': True, 'pinky': True},
     'extended': 4, 'thumb_angle': 171.2, 'thumb_extended': True,
     'pinch_ratio': 1.092, 'thumb_up_offset': 0.54}
```

All 21 landmarks land on the right joints (fingertips, knuckles, wrist):
`reports/real_photo_annotated.png`. Source photo: "Human hand" by FrognerSvart,
Wikimedia Commons, CC0.

### Detection confidence and input size

The same photo, padded to 3071 px on the long side and then fed at two sizes,
sweeping the detection confidence:

| Input | 0.5 | 0.4 | 0.3 | 0.25 | 0.2 | 0.15 | 0.1 | 0.05 |
|---|---|---|---|---|---|---|---|---|
| 3071 px, no cap | miss | miss | miss | miss | found | found | found | found |
| 1280 px cap | found | found | found | found | found | found | found | found |

("found" = 1 hand, score 0.95-0.99, classified open palm.) The detector is
trained on ordinary camera frames and degrades on very large inputs, which is
why `tracker.max_side` now caps the long side at 1280 px before inference. That
cap came out of this measurement; the default confidence of 0.3 is fine once the
input is capped.

### A failure case worth keeping

A second photo, a fist with the knuckles towards the camera, was detected at
confidence 0.3 with score 0.90 but with geometrically impossible landmarks: palm
size 0.051 in normalized units for a hand filling the frame, and a thumb-tip to
index-tip distance of 2.78 palm sizes. The classifier answered "fist", which
happens to be right, but only because "no finger extended and thumb not
straight" is the fallback for a hand whose landmarks make no sense. The model
wants the palm towards the camera; a knuckle-first fist is not something it
understands.

## 3. The whole pipeline, end to end

The synthetic source feeds 268 frames of scripted hand motion (8.8 s at 30 fps)
through the real engine, the real overlay and the real action dispatch, and
records the annotated video:

```
$ python app.py --source synthetic --dry-run --record reports/demo.mp4
frames: 268  mode: pointer  ink strokes: 1
recorded actions: {'moves': 69, 'clicks': 2, 'scroll_events': 16, 'keys': 1}
```

The recording is `reports/demo.mp4` (1280x720, 268 frames) and `reports/demo.gif`.
It shows, in order: cursor movement, two clicks, scrolling, the open palm
switching to draw mode, a circle being drawn with the second hand up, a pinch
undoing it, a second stroke, the fist returning to pointer mode, and the thumb up
pressing enter. The hands are synthetic; the overlay, the mode machine, the ink
and the action log are the real ones. `reports/demo_still.png` is a frame from it.

## 4. Timing

| Step | Measured |
|---|---|
| MediaPipe on a 1280x720 frame, CPU, video mode | 16.9 ms (about 59 fps of headroom) |
| MediaPipe on one still image | 23.8 ms |
| The gesture engine, one frame | 142 us |
| Overlay drawing | included in the loop above; the synthetic run processes about 190 fps with no model |

So the model dominates, and a 30 fps camera leaves roughly 60% of the frame
budget for everything else. This is CPU timing on a server; a laptop will differ.

## 5. Not tested here

Nothing below was run, and none of it is claimed:

- **Live webcam capture.** No camera on this machine. `WebcamSource` compiles
  and fails with a clear message when the device is missing, which is the only
  part exercised.
- **MediaPipe tracking on a real video stream.** Only single images and
  synthetic sequences were run. Video mode's tracking smoothing between frames
  is untested here.
- **`pyautogui` moving the real mouse and pressing real keys on Windows.** No
  display, no Windows. The backend is a thin wrapper (move, click, scroll,
  press) and the recording backend proves the actions arrive in the right order,
  but the operating system side is unverified.
- **The transparent click-through screen overlay** (`screen_overlay.py`). Needs
  a desktop session and a window manager.
- **Accuracy on real hands across users, lighting, camera distance, skin tone.**
  One real photo is not a dataset. The thresholds are geometric and the
  sensitivity sweep above is on a single image.
- **End-to-end latency with a camera.** Estimated from the parts (model 17 ms +
  engine 0.1 ms + smoothing lag), not measured as a round trip.
- **Windows install.** The README steps follow the Python-on-Windows setup this
  user already runs, but they were not executed on Windows.

## 6. What would be measured next, with a camera

1. Detection rate over a recorded clip of the four main gestures, at arm's
   length and at desk distance.
2. False click rate while moving the cursor with an index finger, which is the
   most likely everyday annoyance.
3. Time from pinch to click, and from palm to mode switch, as felt by the user.
4. Whether 0.3 detection confidence holds up in low light, or needs lowering.
