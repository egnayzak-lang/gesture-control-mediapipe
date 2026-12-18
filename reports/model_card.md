# Model card

This project is two layers: a pretrained hand landmark model, and the gesture
logic built on top of it. Both are described here, because the thresholds are
part of the model in practice.

## 1. Hand landmark model

| | |
|---|---|
| Name | MediaPipe Hand Landmarker (`hand_landmarker.task`, float16, version 1) |
| Source | `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task` |
| License | Apache 2.0 (MediaPipe, Google) |
| Size | 7.8 MB, downloaded on first run, not committed |
| Input | RGB image; frames longer than `tracker.max_side` (1280 px) are downscaled first |
| Output | up to `tracker.num_hands` (2) hands, each with 21 landmarks normalized to 0..1, a handedness label ("Left"/"Right") and a score |
| Runtime measured here | 16.9 ms per 1280x720 frame on CPU (video mode, no hands present); 23.8 ms per still image |
| Trained by | Google, on their own hand image corpus; this project does not retrain or fine-tune it |

Landmark layout: wrist at 0, then thumb (1-4), index (5-8), middle (9-12),
ring (13-16), pinky (17-20), each finger running MCP, PIP, DIP, tip.

## 2. Gesture layer

The model only reports joint positions. Everything that decides *what the user
means* is in `src/gesture_control/gestures.py`, from these measurements, all
relative to palm size (wrist to middle MCP) so distance from the camera does not
change the answer:

| Measurement | What it decides |
|---|---|
| joint angle at each finger's PIP | is that finger extended (>= 150 degrees) |
| joint angle at the thumb's IP | is the thumb straight (>= 160 degrees) |
| thumb tip to index tip distance | pinch (<= 0.42 palm sizes) |
| thumb tip height above the thumb MCP | is a straight thumb pointing up (>= 0.30 palm sizes) |

Decision order: thumb up, then pinch (only on a hand that is not closed), then
fist, then index only, then two fingers, then open palm, otherwise "no gesture".
A closed fist and a pinch both bring the thumb tip near the index tip, so the
order and the "not closed" condition are what keep them apart.

The engine (`src/gesture_control/engine.py`) then applies:

- hold times: open palm 400 ms, fist 600 ms, thumb up 500 ms
- cooldowns: click 350 ms, undo 400 ms, command 800 ms, mode switch 500 ms
- 1 euro smoothing on the cursor, and a 15% edge margin before mapping to screen

Every one of those numbers is in `configs/config.yaml`.

## Intended use

Controlling your own computer with your own hand, on your own machine, in front
of your own webcam. The video never leaves the machine: frames are processed in
process and are not written anywhere unless `--record` is given.

## Out of scope

- Any decision about a person. This is an input device, not a classifier of
  people, and the landmark model reports no identity, age, gender or emotion.
- Accessibility use without testing with the actual user. Hand tremor, missing
  fingers, limited range of motion and skin tone are all known weaknesses of
  pose models in general, and nothing here was tuned or measured against them.
- Security. Gestures are visible and easy to imitate; nothing here authenticates
  anyone.

## Measured behaviour and known failure modes

See `reports/evaluation.md` for the numbers behind each of these.

- **Palm orientation matters.** A hand photographed knuckles-first produced
  landmarks whose palm size was 0.05 against a hand filling the frame, i.e.
  garbage, and the gesture came out as "no gesture". The model expects the palm
  side towards the camera, which is also how people sit in front of a webcam.
- **Input size matters.** At 3071 px the detector missed a clearly visible open
  hand at confidence 0.3 and 0.25 and only found it at 0.2 and below; at 1280 px
  it found the same hand at every confidence from 0.05 to 0.5 with score 0.99.
  The app therefore caps the long side at 1280 px.
- **Thresholds were tuned on synthetic hands plus one real photo.** They are
  geometric rather than learned, so they transfer, but the pinch threshold in
  particular may need adjusting for a specific hand and camera.
- **Static poses only.** No motion gestures, so nothing depends on frame rate
  beyond the hold timers.
- **Windows-specific.** Synthetic input does not reach applications running as
  administrator (UIPI). Full-screen exclusive games that capture raw input may
  ignore it too.

## Privacy

No network access at runtime apart from the one-time model download. No frames
are logged or uploaded. `--record` is opt-in and writes locally.
