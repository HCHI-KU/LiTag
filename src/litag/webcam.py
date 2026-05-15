from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import cv2

from litag.config import ExperimentConfig, PipelineName
from litag.detector import detect_qr_pose
from litag.pipelines import build_pipeline
from litag.types import VideoFrameRow
from litag.visualization import create_video_writer, draw_detection_overlay


class WebcamRunner:
    def __init__(self, qr_size_m: float, pipeline: PipelineName) -> None:
        self.config = ExperimentConfig(qr_size_m=qr_size_m)
        self.pipeline_name = pipeline
        self.preprocess = build_pipeline(pipeline, self.config)

    def run(
        self,
        camera_index: int = 0,
        output_dir: Path | None = None,
        width: int | None = None,
        height: int | None = None,
        max_frames: int | None = None,
        show_preview: bool = True,
        record_video: bool = True,
        window_name: str = "LiTag Webcam",
    ) -> None:
        capture = cv2.VideoCapture(camera_index)
        if not capture.isOpened():
            raise RuntimeError(f"Could not open webcam: {camera_index}")

        if width is not None:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)

        rows: list[VideoFrameRow] = []
        writer: cv2.VideoWriter | None = None
        recording_path: Path | None = None
        source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        start_time = time.perf_counter()
        frame_index = 0

        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                timestamp_sec = time.perf_counter() - start_time
                processed = self.preprocess(frame)
                result = detect_qr_pose(processed, qr_size_m=self.config.qr_size_m)

                pose_tx = None
                pose_ty = None
                pose_tz = None
                if result.pose_tvec is not None:
                    pose_tx = float(result.pose_tvec[0][0])
                    pose_ty = float(result.pose_tvec[1][0])
                    pose_tz = float(result.pose_tvec[2][0])

                row = VideoFrameRow(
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
                rows.append(row)

                annotated = draw_detection_overlay(
                    processed,
                    result,
                    frame_index=frame_index,
                    timestamp_sec=timestamp_sec,
                )

                if output_dir is not None and record_video:
                    if writer is None:
                        writer, recording_path = create_video_writer(
                            output_dir / "webcam_recording",
                            annotated,
                            source_fps,
                        )
                    writer.write(annotated)

                if show_preview:
                    cv2.imshow(window_name, annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break

                frame_index += 1
                if max_frames is not None and frame_index >= max_frames:
                    break
        finally:
            capture.release()
            if writer is not None:
                writer.release()
            if show_preview:
                cv2.destroyAllWindows()

        if not rows:
            raise ValueError("No webcam frames were processed.")

        if output_dir is not None:
            self._write_detections(output_dir / "detections.csv", rows)
            self._write_summary(
                output_dir / "summary.json",
                rows,
                camera_index=camera_index,
                source_fps=source_fps,
                recording_path=recording_path,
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
        camera_index: int,
        source_fps: float,
        recording_path: Path | None,
    ) -> None:
        decoded_rows = [row for row in rows if row.decoded]
        corner_rows = [row for row in rows if row.corners_found]
        latencies = [row.latency_ms for row in rows]
        detection_times = [row.timestamp_sec for row in decoded_rows]

        summary = {
            "camera_index": camera_index,
            "pipeline": self.pipeline_name.value,
            "processed_frames": len(rows),
            "source_fps": source_fps,
            "decoded_frames": len(decoded_rows),
            "corners_found_frames": len(corner_rows),
            "decode_rate": len(decoded_rows) / len(rows),
            "corner_found_rate": len(corner_rows) / len(rows),
            "avg_latency_ms": sum(latencies) / len(latencies),
            "first_decode_sec": min(detection_times, default=None),
            "last_decode_sec": max(detection_times, default=None),
            "recording_video": str(recording_path.resolve()) if recording_path else None,
        }
        with path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
