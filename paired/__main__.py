"""Local paired camera training and opt-in broadcast replay augmentation."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def infer(args):
    from paired.extract import broadcast_features
    from paired.model import predict

    model = read(args.model)
    replay = read(args.replay)
    if not args.experimental and (model["sources"] != ["real"] or
                                  not model["metrics"]["vs_stationary"]["beats_stationary"]):
        raise ValueError("Use --experimental for synthetic models or models that failed validation")
    side = model["side"]
    if side not in ("near", "far") or args.output.exists():
        raise ValueError("Expected a side-specific model and a new output path")
    cap = cv2.VideoCapture(str(args.video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not (fps > 0 and 0 <= args.start < args.end):
            raise ValueError("Invalid video or time range")
        first = int(np.ceil(args.start * fps))
        stop = int(np.ceil(args.end * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        angles = []
        for i in range(first, stop):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Missing video frame {i}")
            features = broadcast_features(image, side)
            if features is None:
                raise ValueError(f"Unusable broadcast frame {i}. Select an uninterrupted rally.")
            angles.append(predict(model, features))
    finally:
        cap.release()
    angles = np.asarray(angles, dtype=float)
    if len(angles) < 5 or angles.shape != (stop-first, 2) or not np.isfinite(angles).all():
        raise ValueError("Invalid camera predictions")
    # Centered smoothing avoids a phase delay at impact.
    smooth = np.mean(np.lib.stride_tricks.sliding_window_view(
        np.pad(angles, ((2, 2), (0, 0)), mode="edge"), 5, axis=0), axis=-1)
    rows = np.column_stack((np.arange(first, stop)/fps, smooth-smooth[0]))
    replay.setdefault("pairedCamera", {})[side] = rows.tolist()
    with args.output.open("x", encoding="utf8") as out:
        json.dump(replay, out, allow_nan=False)
    print(f"Added {len(rows)} {side} camera samples to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    extract = commands.add_parser("extract")
    extract.add_argument("manifest", type=Path)
    train = commands.add_parser("train")
    train.add_argument("sessions", nargs="+", type=Path)
    train.add_argument("--allow-synthetic", action="store_true")
    apply = commands.add_parser("apply")
    apply.add_argument("--experimental", action="store_true")
    for key in ("model", "video", "replay"):
        apply.add_argument(key, type=Path)
    for key in ("start", "end"):
        apply.add_argument("--"+key, type=float, required=True)
    for cmd in (extract, train, apply):
        cmd.add_argument("-o", "--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output filename")
    if args.cmd == "extract":
        from paired.extract import extract
        extract(args.manifest, args.output)
    elif args.cmd == "train":
        from paired.model import train
        train(args.sessions, args.output, allow_synthetic=args.allow_synthetic)
        print(json.dumps(read(args.output).get("metrics"), indent=2))
    else:
        infer(args)


if __name__ == "__main__":
    main()
