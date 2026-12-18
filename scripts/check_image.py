#!/usr/bin/env python3
"""Run the hand tracker and the gesture classifier on a still image.

Useful as a sanity check without a camera:

    python scripts/check_image.py --image photo.jpg --out reports/annotated.png

It prints the landmarks' features and the gesture that would be triggered, and
optionally writes an annotated copy of the image.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from gesture_control.config import Config  # noqa: E402
from gesture_control.gestures import classify, features  # noqa: E402
from gesture_control.overlay import draw_skeleton  # noqa: E402
from gesture_control.tracker import HandTracker, ensure_model  # noqa: E402


def pad(image, factor: float):
    """Add margin around the image so the hand is not cropped by the frame."""
    height, width = image.shape[:2]
    canvas = cv2.copyMakeBorder(
        image,
        int(height * (factor - 1) / 2),
        int(height * (factor - 1) / 2),
        int(width * (factor - 1) / 2),
        int(width * (factor - 1) / 2),
        cv2.BORDER_CONSTANT,
        value=(235, 235, 235),
    )
    return canvas


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Classify the gesture in a still image.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", help="write an annotated copy here")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--model", default=str(ROOT / "models" / "hand_landmarker.task"))
    parser.add_argument("--pad", type=float, default=1.0, help="add margin around the image (1.8 works well)")
    parser.add_argument(
        "--max-side",
        type=int,
        default=1280,
        help="downscale so the longest side is at most this many pixels; the detector "
        "is trained on ordinary camera frames and is unreliable on very large images",
    )
    parser.add_argument("--confidence", type=float, default=0.2)
    args = parser.parse_args(argv)

    cfg = Config.load(args.config)
    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"could not read {args.image}")
    if args.pad and args.pad > 1.0:
        image = pad(image, args.pad)
    if args.max_side:
        height, width = image.shape[:2]
        longest = max(height, width)
        if longest > args.max_side:
            factor = args.max_side / longest
            image = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)

    tracker = HandTracker(
        ensure_model(args.model),
        num_hands=2,
        min_hand_detection_confidence=args.confidence,
        min_hand_presence_confidence=args.confidence,
        min_tracking_confidence=args.confidence,
        video_mode=False,
        max_side=0,  # the script already downscales with --max-side
    )
    try:
        hands = tracker.detect(image, 0)
    finally:
        tracker.close()

    print(f"{args.image}: {len(hands)} hand(s) detected")
    for hand in hands:
        data = features(hand, cfg)
        print(f"  {hand.handedness} (score {hand.score:.2f}) -> {classify(hand, cfg).label}")
        print(f"    {data.as_dict()}")
        draw_skeleton(image, hand, color=(0, 255, 0))
        cv2.putText(
            image,
            f"{hand.handedness}: {classify(hand, cfg).label}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.out, image)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
