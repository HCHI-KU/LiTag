from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from litag.types import DetectionResult


def to_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image.copy()


def draw_detection_overlay(
    image: np.ndarray,
    result: DetectionResult,
    frame_index: int,
    timestamp_sec: float,
) -> np.ndarray:
    canvas = to_bgr(image)
    status = "decoded" if result.detected else "not-decoded"
    color = (0, 200, 0) if result.detected else (0, 0, 255)
    cv2.putText(
        canvas,
        f"frame={frame_index} t={timestamp_sec:.2f}s status={status}",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA,
    )

    if result.payload:
        cv2.putText(
            canvas,
            f"payload={result.payload}",
            (16, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )

    if result.corners is not None:
        quad = result.corners.reshape(-1, 1, 2).astype(np.int32)
        cv2.polylines(canvas, [quad], True, (0, 255, 255), 2)
        center = np.mean(result.corners, axis=0).astype(int)
        cv2.circle(canvas, tuple(center), 4, (255, 0, 0), -1)

    return canvas


def create_video_writer(
    output_stem: Path,
    sample_frame: np.ndarray,
    fps: float,
) -> tuple[cv2.VideoWriter, Path]:
    height, width = sample_frame.shape[:2]
    target_fps = fps if fps > 0 else 10.0
    candidates = [
        ("mp4v", output_stem.with_suffix(".mp4")),
        ("MJPG", output_stem.with_suffix(".avi")),
    ]
    for codec, path in candidates:
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*codec),
            target_fps,
            (width, height),
        )
        if writer.isOpened():
            return writer, path
        writer.release()
    raise RuntimeError("Could not create a video writer.")
