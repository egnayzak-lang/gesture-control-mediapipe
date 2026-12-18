# Gesture control with MediaPipe

Control the computer with your hands: the webcam tracks both hands, the index
finger moves the mouse pointer, a pinch clicks, an open palm switches to
drawing on the screen, and held gestures fire commands. Built with MediaPipe's
hand landmark model and OpenCV, with a thin desktop-control layer that uses
`pyautogui` on Windows.

![Demo frame](reports/demo_still.png)

*Frame from `reports/demo.mp4`. The hands in that clip are synthetic (see
[What was tested](#what-was-tested-and-what-was-not)), drawn from the same
landmark format the camera produces; the overlay, the mode machine, the ink and
the action log are the real ones.*

## Demo

![Demo](reports/demo.gif)

## What was verified

This was built on a headless Linux machine with no camera, so the honest split
matters more than usual:

| check | result |
|---|---|
| Automated test suite (no camera, no display) | **170 passed** |
| Real photo through the real MediaPipe model, then this classifier | 1 hand, 21 landmarks on the right joints, **classified open palm** (score 0.96) |
| Whole pipeline on a scripted sequence: frames -> engine -> actions -> overlay -> video | 268 frames, **69 cursor moves, 2 clicks, 16 scrolls, 1 key, 2 strokes with 1 undo**, `reports/demo.mp4` |
| MediaPipe inference speed, CPU, 1280x720 | **16.9 ms per frame** (~59 fps of headroom) |
| Gesture engine cost | 142 us per frame |
| Live webcam capture, MediaPipe tracking on a real stream, `pyautogui` on Windows, the transparent screen overlay | **not tested** - no camera, no display, no Windows here |

`reports/evaluation.md` has the method, the numbers, the failure cases and what
to measure next with a camera.

## Gesture map

| Gesture | Pointer mode | Draw mode |
|---|---|---|
| Index finger up | move the cursor | draw a stroke |
| Pinch (thumb + index tips together) | left click | undo the last stroke |
| Index + middle up | scroll | - |
| Open palm, held 0.4 s | switch to draw mode | pen up (stay in draw mode) |
| Fist, held 0.6 s | pause all control | back to pointer mode |
| Thumb up, held 0.5 s | press the mapped key (`enter` by default) | press the mapped key |

A closed fist never counts as a pinch, and a pinch only counts on a hand that is
not closed: both put the thumb tip near the index tip, so the classifier
separates them by whether any other finger is extended.

With two hands up, the right hand drives the pointer and the pen, and the left
hand can switch modes without interrupting a stroke. A single left hand works
the same way for a left-handed user.

Keyboard shortcuts in the preview window: `q` quit, `d` toggle draw mode,
`p` pause, `c` clear the ink.

## Install (Windows)

1. Install Python 3.10-3.12 from python.org. Tick **Add Python to PATH**.
2. Open the folder in VS Code and use a PowerShell terminal:

   ```powershell
   python -m venv .venv
   .venv\Scripts\python -m pip install --upgrade pip
   .venv\Scripts\python -m pip install -r requirements.txt
   ```

   Call `.venv\Scripts\python` directly instead of activating the venv: on a
   default Windows install the activation script is blocked by the PowerShell
   execution policy.

3. Let desktop apps use the camera: **Settings > Privacy & security > Camera**
   and turn on **Let desktop apps access your camera** (and the camera itself).
   If a privacy shutter or a vendor app (Dell, Lenovo, HP) can block the camera,
   check that too.

4. Download the hand landmark model once (7.8 MB):

   ```powershell
   .venv\Scripts\python scripts\fetch_model.py
   ```

   `app.py` also downloads it automatically on first run if it is missing.

## Run

```powershell
.venv\Scripts\python app.py
```

The preview window opens with the tracked hand, the current mode, the gesture
map for that mode and the last actions. The mouse and keyboard are driven for
real. To stop instantly, slam the mouse into a screen corner: `pyautogui`'s
fail-safe is left on and the app pauses instead of fighting you.

Other ways to run it:

```powershell
.venv\Scripts\python app.py --dry-run              # same pipeline, actions recorded not performed
.venv\Scripts\python app.py --source synthetic --dry-run --record out\demo.mp4
.venv\Scripts\python app.py --camera 1 --screen 2560x1440
.venv\Scripts\python app.py --list-gestures
.venv\Scripts\python scripts\check_image.py --image photo.jpg --out annotated.png
```

`--dry-run` is the safe way to check that the camera and the model work before
letting the app take over the mouse.

## How it works

```
camera frame ──> HandTracker (MediaPipe HandLandmarker, 21 landmarks/hand)
             ──> gestures.classify   (static shape: fist, pinch, index, palm, thumb up)
             ──> GestureEngine       (modes, hold times, cooldowns, smoothing, ink)
             ──> ActionBackend       (pyautogui: move, click, scroll, key)
             ──> overlay             (skeleton, mode, gesture map, ink, action log)
```

| Path | What it owns |
|---|---|
| `src/gesture_control/landmarks.py` | landmark indices, palm-size normalisation, joint angles, pinch distance |
| `src/gesture_control/gestures.py` | one hand shape -> one `Gesture`, thresholds from the config |
| `src/gesture_control/engine.py` | the gesture map: modes, hold times, cooldowns, cursor mapping, ink |
| `src/gesture_control/filters.py` | 1 euro smoothing, hold detection, edge triggers |
| `src/gesture_control/pointer.py` | camera coordinates -> screen pixels |
| `src/gesture_control/canvas.py` | strokes, undo, rendering |
| `src/gesture_control/tracker.py` | MediaPipe wrapper and model download |
| `src/gesture_control/actions.py` | the real desktop backend and a recording one |
| `src/gesture_control/overlay.py` | everything drawn on the preview frame |
| `src/gesture_control/screen_overlay.py` | transparent click-through window for drawing on the real screen |
| `src/gesture_control/synthetic.py` | hands built from forward kinematics (tests and demo) |
| `src/gesture_control/sources.py` | webcam, video file, scripted synthetic source |
| `app.py` | the loop that ties it together |

The engine never imports OpenCV, MediaPipe or pyautogui. It takes landmarks and
a timestamp and returns actions, which is why the whole gesture map can be
tested on a machine with no camera.

## Configuration

`configs/config.yaml` holds every threshold: hold times, cooldowns, pinch
distance, finger-extension angle, pointer margin, smoothing, the scroll gain
and the key each command maps to. A second file can override only the keys it
names:

```powershell
.venv\Scripts\python app.py --config configs\my-tuned.yaml
```

Start with `gestures.pinch_ratio` (raise it if pinches are missed, lower it if
pinches fire by accident) and `pointer.smoothing` (lower is smoother and
laggier).

## What was tested and what was not

Everything below was run on a headless Linux machine with no camera.

| Part | Status |
|---|---|
| Gesture classification on synthetic hands (every gesture, rotations, scales) | tested, 170 automated tests |
| The whole gesture map: modes, hold times, cooldowns, clicks, scroll, ink, undo, two hands | tested, driven by the engine tests |
| MediaPipe model loading and detection on a real hand photo | tested: 21 landmarks, classified as open palm (`reports/real_photo_annotated.png`) |
| The full pipeline end to end (frames -> engine -> actions -> overlay -> video) | tested on the scripted synthetic source, `reports/demo.mp4` |
| Live webcam capture | **not tested here** - no camera on this machine |
| MediaPipe tracking on a real video stream | **not tested here** |
| `pyautogui` driving the real mouse and keyboard on Windows | **not tested here** - no display, no Windows |
| The transparent screen overlay (`screen_overlay.py`) | **not tested here** - needs a desktop |
| Accuracy on real hands across users, lighting and camera distance | **not measured** - one real photo only |

`reports/evaluation.md` has the numbers, the method and the failure modes found
along the way. The suite is 170 tests.

## Limitations

- The landmark model is trained on hands seen palm-towards the camera. A fist
  photographed knuckles-first produces nonsense landmarks (measured: palm size
  0.05 against a hand spanning the frame), so hold the palm towards the camera.
- Input size matters more than the confidence threshold: the same photo was
  missed at confidence 0.3 when fed at 3071 px and found at every confidence
  from 0.05 to 0.5 once capped at 1280 px, which is what the app does.
- Static poses only. There are no swipe or motion gestures, so a gesture never
  depends on speed.
- Right click, drag-and-drop and multi-monitor mapping are not mapped.
- Windows will not deliver synthetic input to windows running as administrator
  (UIPI), so the app cannot control elevated applications.
- A camera at 30 fps gives a control loop in the 30-60 ms range; the cursor is
  smoothed, which adds a little lag on fast movements.

## Tests

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

The tracker tests skip themselves when the model file is absent, so the suite
runs on a fresh clone before `scripts\fetch_model.py`.

## License

MIT, see `LICENSE`.

## Credits

- Hand landmarks: [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
  (Apache 2.0).
- Real-hand verification photo: "Human hand" by FrognerSvart, Wikimedia Commons,
  CC0.
- License: MIT (see `LICENSE`).
