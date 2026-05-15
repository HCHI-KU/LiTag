from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import cv2

from litag.config import ExperimentConfig, PipelineName
from litag.detector import detect_qr_pose
from litag.pipelines import build_pipeline
from litag.types import DetectionResult, VideoFrameRow
from litag.visualization import create_video_writer, draw_detection_overlay


class VideoRunner:
    def __init__(self, qr_size_m: float, pipeline: PipelineName) -> None:
        self.config = ExperimentConfig(qr_size_m=qr_size_m)
        self.pipeline_name = pipeline
        self.preprocess = build_pipeline(pipeline, self.config)

    def run(
        self,
        video_path: Path,
        output_dir: Path,
        frame_step: int = 1,
        max_frames: int | None = None,
        write_annotated_video: bool = True,
    ) -> None:
        if frame_step < 1:
            raise ValueError("frame_step must be >= 1")
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        output_dir.mkdir(parents=True, exist_ok=True)

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sampled_fps = source_fps / frame_step if source_fps > 0 else 0.0

        rows: list[VideoFrameRow] = []
        writer: cv2.VideoWriter | None = None
        annotated_path: Path | None = None

        frame_index = 0
        processed_count = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                if frame_index % frame_step != 0:
                    frame_index += 1
                    continue

                processed = self.preprocess(frame)
                result = detect_qr_pose(processed, qr_size_m=self.config.qr_size_m)
                timestamp_sec = frame_index / source_fps if source_fps > 0 else 0.0

                pose_tx = None
                pose_ty = None
                pose_tz = None
                if result.pose_tvec is not None:
                    pose_tx = float(result.pose_tvec[0][0])
                    pose_ty = float(result.pose_tvec[1][0])
                    pose_tz = float(result.pose_tvec[2][0])

                rows.append(
                    VideoFrameRow(
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                        pipeline=self.pipeline_name.value,
                        corners_found=result.corners is not None,
                        decoded=result.detected,
                        payload=result.payload,
                        latency_ms=result.latency_ms,
                        pose_tx_m=pose_tx,
                        pose_ty_m=pose_ty,
                        pose_tz_m=pose_tz,
                    )
                )

                if write_annotated_video:
                    annotated = draw_detection_overlay(
                        processed,
                        result,
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                    )
                    if writer is None:
                        writer, annotated_path = create_video_writer(
                            output_dir / "annotated",
                            annotated,
                            sampled_fps,
                        )
                    writer.write(annotated)

                processed_count += 1
                frame_index += 1

                if max_frames is not None and processed_count >= max_frames:
                    break
        finally:
            capture.release()
            if writer is not None:
                writer.release()

        if not rows:
            raise ValueError("No frames were processed. Check frame_step and video contents.")

        self._write_detections(output_dir / "detections.csv", rows)
        self._write_summary(
            output_dir / "summary.json",
            rows,
            video_path=video_path,
            total_frames=total_frames,
            source_fps=source_fps,
            sampled_fps=sampled_fps,
            annotated_path=annotated_path,
        )

    @staticmethod
    def _write_detections(path: Path, rows: list[VideoFrameRow]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
            writer.writeheader()
            for row in rows:
                writer.writerow(asdict(row))

    def _write_summary(
        self,
        path: Path,
        rows: list[VideoFrameRow],
        video_path: Path,
        total_frames: int,
        source_fps: float,
        sampled_fps: float,
        annotated_path: Path | None,
    ) -> None:
        decoded_rows = [row for row in rows if row.decoded]
        corner_rows = [row for row in rows if row.corners_found]
        latencies = [row.latency_ms for row in rows]
        detection_times = [row.timestamp_sec for row in decoded_rows]

        summary = {
            "video_path": str(video_path.resolve()),
            "pipeline": self.pipeline_name.value,
            "processed_frames": len(rows),
            "total_frames": total_frames,
            "source_fps": source_fps,
            "sampled_fps": sampled_fps,
            "decoded_frames": len(decoded_rows),
            "corners_found_frames": len(corner_rows),
            "decode_rate": len(decoded_rows) / len(rows),
            "corner_found_rate": len(corner_rows) / len(rows),
            "avg_latency_ms": sum(latencies) / len(latencies),
            "first_decode_sec": min(detection_times, default=None),
            "last_decode_sec": max(detection_times, default=None),
            "annotated_video": str(annotated_path.resolve()) if annotated_path else None,
        }
        with path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
