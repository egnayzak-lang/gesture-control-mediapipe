#!/usr/bin/env python3
"""Gesture control: run the whole pipeline.

    python app.py --dry-run                     # synthetic hands, no desktop control
    python app.py --dry-run --source synthetic --record out/demo.mp4
    python app.py                               # webcam, real mouse control

The pipeline is: frames -> MediaPipe hand landmarks -> gesture classification ->
engine (modes, holds, cooldowns) -> actions -> mouse/keyboard, with an overlay
drawn on every frame.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from gesture_control.actions import MockBackend, PyAutoGUIBackend, apply_actions  # noqa: E402
from gesture_control.config import Config  # noqa: E402
from gesture_control.engine import GestureEngine  # noqa: E402
from gesture_control.overlay import LEGEND, render  # noqa: E402
from gesture_control.pointer import ScreenSize  # noqa: E402
from gesture_control.screen_overlay import try_create as create_screen_overlay  # noqa: E402
from gesture_control.sources import SyntheticSource, VideoFileSource, WebcamSource  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Control the computer with hand gestures (MediaPipe).")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"), help="YAML config file")
    parser.add_argument("--source", choices=("webcam", "video", "synthetic"), default="webcam")
    parser.add_argument("--video", help="video file for --source video")
    parser.add_argument("--camera", type=int, help="camera index (overrides the config)")
    parser.add_argument("--model", help="path to hand_landmarker.task (downloaded on first run)")
    parser.add_argument("--screen", help="screen size as WIDTHxHEIGHT, e.g. 1920x1080")
    parser.add_argument("--dry-run", action="store_true", help="record actions instead of moving the real mouse")
    parser.add_argument("--record", help="write the annotated video to this path")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    parser.add_argument("--no-window", action="store_true", help="do not open the preview window")
    parser.add_argument("--no-screen-overlay", action="store_true", help="do not draw on the real screen")
    parser.add_argument("--list-gestures", action="store_true", help="print the gesture map and exit")
    return parser


def parse_screen(text: str | None) -> ScreenSize | None:
    if not text:
        return None
    try:
        width, height = text.lower().split("x")
        return ScreenSize(int(width), int(height))
    except ValueError as error:
        raise SystemExit(f"--screen must look like 1920x1080, got {text!r}") from error


def detect_screen(explicit: str | None, dry_run: bool) -> ScreenSize:
    parsed = parse_screen(explicit)
    if parsed is not None:
        return parsed
    if not dry_run:
        try:
            import pyautogui  # noqa: PLC0415

            width, height = pyautogui.size()
            return ScreenSize(int(width), int(height))
        except Exception as error:
            print(f"could not read the screen size ({error}); assuming 1920x1080", file=sys.stderr)
    return ScreenSize(1920, 1080)


def print_gesture_map() -> None:
    print("gesture          pointer mode          draw mode")
    print("---------------  --------------------  --------------------")
    for gesture, pointer_action, draw_action in LEGEND:
        print(f"{gesture.label:15s}  {pointer_action:20s}  {draw_action:20s}")
    print("\nHold times: open palm 400 ms, fist 600 ms, thumb up 500 ms.")


def build_source(args, cfg: Config):
    if args.source == "video":
        if not args.video:
            raise SystemExit("--source video needs --video PATH")
        return VideoFileSource(args.video)
    if args.source == "synthetic":
        return SyntheticSource(
            fps=int(cfg.get("camera.fps", 30)),
            width=int(cfg.get("camera.width", 1280)),
            height=int(cfg.get("camera.height", 720)),
        )
    index = args.camera if args.camera is not None else int(cfg.get("camera.index", 0))
    return WebcamSource(
        index=index,
        width=int(cfg.get("camera.width", 1280)),
        height=int(cfg.get("camera.height", 720)),
        fps=int(cfg.get("camera.fps", 30)),
    )


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_gestures:
        print_gesture_map()
        return 0

    cfg = Config.load(args.config)
    screen = detect_screen(args.screen, args.dry_run)
    engine = GestureEngine(cfg, screen)

    if args.dry_run:
        backend = MockBackend()
    else:
        try:
            backend = PyAutoGUIBackend()
        except Exception as error:
            print(
                f"could not take control of the mouse and keyboard: {error}\n"
                "Install the runtime requirements (pip install -r requirements.txt) and run "
                "with a desktop session, or use --dry-run to run the pipeline without "
                "touching the real mouse.",
                file=sys.stderr,
            )
            return 2

    try:
        source = build_source(args, cfg)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1

    tracker = None
    if args.source != "synthetic":
        from gesture_control.tracker import HandTracker, ensure_model  # noqa: PLC0415

        model_path = ensure_model(args.model or cfg.get("tracker.model", "models/hand_landmarker.task"))
        tracker = HandTracker(
            model_path,
            num_hands=int(cfg.get("tracker.num_hands", 2)),
            min_hand_detection_confidence=float(cfg.get("tracker.min_hand_detection_confidence", 0.3)),
            min_hand_presence_confidence=float(cfg.get("tracker.min_hand_presence_confidence", 0.3)),
            min_tracking_confidence=float(cfg.get("tracker.min_tracking_confidence", 0.3)),
            max_side=int(cfg.get("tracker.max_side", 1280)),
        )

    overlay_window = None
    if not args.dry_run and not args.no_screen_overlay and args.source == "webcam":
        overlay_window = create_screen_overlay(screen)

    writer = None
    if args.record:
        Path(args.record).parent.mkdir(parents=True, exist_ok=True)
        fps = float(cfg.get("camera.fps", 30))
        frame_width = int(cfg.get("camera.width", 1280))
        frame_height = int(cfg.get("camera.height", 720))
        writer = cv2.VideoWriter(
            str(args.record), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_width, frame_height)
        )

    note = None
    if args.source == "synthetic":
        note = "synthetic hand sequence - no camera"
    elif args.dry_run:
        note = "dry run - actions recorded, desktop untouched"

    action_lines: list[str] = []
    move_count = 0
    frames = 0
    fps_estimate = 0.0
    last_time = time.perf_counter()
    window_ok = not args.no_window

    try:
        while True:
            frame, timestamp, hands = source.read()
            if frame is None:
                break
            if tracker is not None:
                hands = tracker.detect(frame, timestamp)

            actions = engine.step(hands, timestamp)
            try:
                apply_actions(actions, backend)
            except Exception as error:  # pyautogui fail-safe, or a locked desktop
                print(f"action failed ({error}); pausing control", file=sys.stderr)
                engine.keyboard("p")
            move_count += sum(1 for action in actions if action.kind == "move")
            # Cursor moves are too frequent to list; they are counted in the HUD.
            action_lines.extend(str(action) for action in actions if action.kind not in ("move", "pen_move"))

            now = time.perf_counter()
            delta = max(now - last_time, 1e-6)
            last_time = now
            fps_estimate = 1.0 / delta if fps_estimate == 0 else 0.9 * fps_estimate + 0.1 * (1.0 / delta)

            frame = render(
                frame,
                hands or [],
                engine.state(),
                engine.canvas,
                fps_estimate,
                action_lines,
                screen=screen,
                note=note,
                moves=move_count,
            )

            if overlay_window is not None:
                overlay_window.update(engine.canvas)
            if writer is not None:
                writer.write(frame)

            frames += 1
            if window_ok:
                try:
                    cv2.imshow("gesture control", frame)
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error as error:
                    print(f"no preview window ({error}); continuing headless", file=sys.stderr)
                    window_ok = False
                    key = 255
                if key in (ord("q"), 27):
                    break
                if key != 255:
                    action_lines.extend(str(action) for action in engine.keyboard(chr(key)))

            if args.max_frames and frames >= args.max_frames:
                break
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        source.release()
        if tracker is not None:
            tracker.close()
        if overlay_window is not None:
            overlay_window.close()
        if writer is not None:
            writer.release()
        if window_ok:
            cv2.destroyAllWindows()

    print(f"frames: {frames}  mode: {engine.mode}  ink strokes: {len(engine.canvas.strokes)}")
    if isinstance(backend, MockBackend):
        print(f"recorded actions: {backend.counts()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
