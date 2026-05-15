from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from litag.config import PipelineName


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LiTag QR detection on a webcam stream.")
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Camera index to open with OpenCV.",
    )
    parser.add_argument(
        "--pipeline",
        choices=[member.value for member in PipelineName],
        default=PipelineName.CLASSICAL_GEO.value,
        help="Preprocessing pipeline to apply before QR detection.",
    )
    parser.add_argument(
        "--qr-size-m",
        type=float,
        default=0.21,
        help="Physical QR/LiTag side length in meters.",
    )
    parser.add_argument(
        "--width",
        type=int,
        help="Optional capture width.",
    )
    parser.add_argument(
        "--height",
        type=int,
        help="Optional capture height.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Optional directory where detections.csv, summary.json, and recording video are written.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        help="Optional cap on the number of frames to process.",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Disable the live preview window.",
    )
    parser.add_argument(
        "--no-recording",
        action="store_true",
        help="Do not save an annotated recording even when output-dir is set.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from litag.webcam import WebcamRunner

    runner = WebcamRunner(
        qr_size_m=args.qr_size_m,
        pipeline=PipelineName(args.pipeline),
    )
    runner.run(
        camera_index=args.camera_index,
        output_dir=args.output_dir,
        width=args.width,
        height=args.height,
        max_frames=args.max_frames,
        show_preview=not args.no_preview,
        record_video=not args.no_recording,
    )


if __name__ == "__main__":
    main()
