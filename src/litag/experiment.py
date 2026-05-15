from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import cv2

from litag.config import ExperimentConfig, PipelineName
from litag.detector import detect_qr_pose
from litag.pipelines import build_pipeline
from litag.types import EvaluationRow, SampleRecord


def load_manifest(path: Path) -> list[SampleRecord]:
    records: list[SampleRecord] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            records.append(
                SampleRecord(
                    sample_id=row["sample_id"],
                    image_path=Path(row["image_path"]),
                    distance_m=float(row["distance_m"]),
                    angle_deg=float(row["angle_deg"]),
                    lighting=row["lighting"],
                    blur=row["blur"].strip().lower() == "true",
                )
            )
    return records


def _resolve_image_path(manifest_path: Path, image_path: Path) -> Path:
    if image_path.is_absolute():
        return image_path
    candidates = [
        (manifest_path.parent / image_path).resolve(),
        (manifest_path.parent.parent / image_path).resolve(),
        image_path.resolve(),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


class ExperimentRunner:
    def __init__(self, qr_size_m: float, pipelines: list[PipelineName]) -> None:
        self.config = ExperimentConfig(qr_size_m=qr_size_m)
        self.pipelines = pipelines

    def run(self, manifest_path: Path, output_dir: Path) -> None:
        records = load_manifest(manifest_path)
        if not records:
            raise ValueError(f"Manifest is empty: {manifest_path}")
        output_dir.mkdir(parents=True, exist_ok=True)

        rows: list[EvaluationRow] = []
        for pipeline_name in self.pipelines:
            preprocess = build_pipeline(pipeline_name, self.config)
            for record in records:
                image_path = _resolve_image_path(manifest_path, record.image_path)
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise FileNotFoundError(f"Could not read image: {image_path}")
                processed = preprocess(image)
                result = detect_qr_pose(
                    processed,
                    qr_size_m=self.config.qr_size_m,
                )
                rows.append(
                    EvaluationRow(
                        sample_id=record.sample_id,
                        pipeline=pipeline_name.value,
                        detected=result.detected,
                        latency_ms=result.latency_ms,
                        payload=result.payload,
                        distance_m=record.distance_m,
                        angle_deg=record.angle_deg,
                        lighting=record.lighting,
                        blur=record.blur,
                    )
                )

        self._write_metrics(output_dir / "metrics.csv", rows)
        self._write_summary(output_dir / "summary.json", rows)

    def _write_metrics(self, path: Path, rows: list[EvaluationRow]) -> None:
        if not rows:
            raise ValueError("No evaluation rows were produced.")
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
            writer.writeheader()
            for row in rows:
                writer.writerow(asdict(row))

    def _write_summary(self, path: Path, rows: list[EvaluationRow]) -> None:
        grouped: dict[str, list[EvaluationRow]] = defaultdict(list)
        for row in rows:
            grouped[row.pipeline].append(row)

        summary: dict[str, dict[str, object]] = {}
        for pipeline_name, pipeline_rows in grouped.items():
            summary[pipeline_name] = {
                "overall": self._aggregate_rows(pipeline_rows),
                "by_distance_m": self._group_and_aggregate(
                    pipeline_rows,
                    key_fn=lambda row: row.distance_m,
                ),
                "by_angle_deg": self._group_and_aggregate(
                    pipeline_rows,
                    key_fn=lambda row: row.angle_deg,
                ),
                "by_lighting": self._group_and_aggregate(
                    pipeline_rows,
                    key_fn=lambda row: row.lighting,
                ),
                "by_blur": self._group_and_aggregate(
                    pipeline_rows,
                    key_fn=lambda row: row.blur,
                ),
            }

        with path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)

    @staticmethod
    def _aggregate_rows(rows: list[EvaluationRow]) -> dict[str, float]:
        detection_rate = sum(row.detected for row in rows) / len(rows)
        latency_avg = sum(row.latency_ms for row in rows) / len(rows)
        detected_distances = [row.distance_m for row in rows if row.detected]
        return {
            "count": len(rows),
            "detection_rate": detection_rate,
            "avg_latency_ms": latency_avg,
            "max_detected_distance_m": max(detected_distances, default=0.0),
        }

    def _group_and_aggregate(
        self,
        rows: list[EvaluationRow],
        key_fn,
    ) -> dict[str, dict[str, float]]:
        buckets: dict[str, list[EvaluationRow]] = defaultdict(list)
        for row in rows:
            buckets[str(key_fn(row))].append(row)
        return {
            bucket: self._aggregate_rows(bucket_rows)
            for bucket, bucket_rows in buckets.items()
        }
