from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from litag.config import PipelineName


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LiTag preprocessing experiments.")
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="CSV manifest with image paths and capture metadata.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where metrics.csv and summary.json will be written.",
    )
    parser.add_argument(
        "--pipeline",
        action="append",
        choices=[member.value for member in PipelineName],
        help="Pipeline(s) to run. Omit to run every registered pipeline.",
    )
    parser.add_argument(
        "--qr-size-m",
        type=float,
        default=0.21,
        help="Physical QR/LiTag side length in meters.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from litag.experiment import ExperimentRunner

    pipelines = (
        [PipelineName(name) for name in args.pipeline]
        if args.pipeline
        else list(PipelineName)
    )
    runner = ExperimentRunner(qr_size_m=args.qr_size_m, pipelines=pipelines)
    runner.run(manifest_path=args.manifest, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
