"""Build synthetic recorded clips from one image for performance measurement.

The image is never copied into the repository by this script; write clips under
a gitignored data directory. Use only images you are allowed to process. The
output clips are synthetic (moving mark + noise per frame), not real footage.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--out-dir", default="data/live_stream/clips")
    parser.add_argument("--clips", type=int, default=6)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--native-fps", type=float, default=8.0)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    args = parser.parse_args(argv)

    if args.clips < 1 or args.seconds <= 0 or args.native_fps <= 0:
        print("--clips and positive --seconds/--native-fps are required", file=sys.stderr)
        return 2
    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        print(f"cannot read image: {args.image}", file=sys.stderr)
        return 2
    base = cv2.resize(image, (args.width, args.height))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_count = int(round(args.seconds * args.native_fps))
    rng = np.random.default_rng(0)
    for clip_index in range(args.clips):
        path = out_dir / f"clip-{clip_index + 1:02d}.mp4"
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            args.native_fps,
            (args.width, args.height),
        )
        if not writer.isOpened():
            print(f"cannot open video writer for {path}", file=sys.stderr)
            return 2
        for frame_index in range(frame_count):
            frame = base.copy()
            x = 4 + (frame_index * 3 + clip_index * 7) % max(1, args.width - 24)
            cv2.rectangle(frame, (x, 4), (x + 12, 16), (255, 255, 255), -1)
            noise = rng.integers(0, 3, size=frame.shape, dtype=np.uint8)
            frame = cv2.add(frame, noise)
            writer.write(frame)
        writer.release()
        print(f"wrote {path} ({frame_count} frames at {args.native_fps} fps)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
