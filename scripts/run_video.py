from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from litag.config import PipelineName


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LiTag QR detection on a video file.")
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="Input video path, for example .mp4 or .avi.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where detections.csv, summary.json, and annotated video will be written.",
    )
    parser.add_argument(
        "--pipeline",
        choices=[member.value for member in PipelineName],
        default=PipelineName.CLASSICAL_GEO.value,
        help="Preprocessing pipeline to apply before QR detection.",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=1,
        help="Process every Nth frame. 1 means all frames.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        help="Optional cap on the number of sampled frames to process.",
    )
    parser.add_argument(
        "--qr-size-m",
        type=float,
        default=0.21,
        help="Physical QR/LiTag side length in meters.",
    )
    parser.add_argument(
        "--no-annotated-video",
        action="store_true",
        help="Skip writing an annotated output video.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from litag.video import VideoRunner

    runner = VideoRunner(
        qr_size_m=args.qr_size_m,
        pipeline=PipelineName(args.pipeline),
    )
    runner.run(
        video_path=args.video,
        output_dir=args.output_dir,
        frame_step=args.frame_step,
        max_frames=args.max_frames,
        write_annotated_video=not args.no_annotated_video,
    )


if __name__ == "__main__":
    main()
