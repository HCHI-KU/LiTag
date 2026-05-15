from __future__ import annotations

import time

import cv2
import numpy as np

from litag.types import DetectionResult


def _build_object_points(qr_size_m: float) -> np.ndarray:
    half = qr_size_m / 2.0
    return np.array(
        [
            [-half, -half, 0.0],
            [half, -half, 0.0],
            [half, half, 0.0],
            [-half, half, 0.0],
        ],
        dtype=np.float32,
    )


def _default_camera_matrix(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    focal = float(max(height, width))
    return np.array(
        [
            [focal, 0.0, width / 2.0],
            [0.0, focal, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def detect_qr_pose(
    image: np.ndarray,
    qr_size_m: float,
    camera_matrix: np.ndarray | None = None,
    dist_coeffs: np.ndarray | None = None,
) -> DetectionResult:
    started = time.perf_counter()
    detector = cv2.QRCodeDetector()
    payload, corners, _ = detector.detectAndDecode(image)
    latency_ms = (time.perf_counter() - started) * 1000.0
    if corners is None or len(corners) == 0:
        return DetectionResult(
            detected=False,
            payload="",
            corners=None,
            latency_ms=latency_ms,
        )

    image_points = corners.reshape(4, 2).astype(np.float32)
    pose_rvec = None
    pose_tvec = None
    cam_matrix = camera_matrix if camera_matrix is not None else _default_camera_matrix(image)
    dist = dist_coeffs if dist_coeffs is not None else np.zeros((4, 1), dtype=np.float32)
    success, rvec, tvec = cv2.solvePnP(
        _build_object_points(qr_size_m),
        image_points,
        cam_matrix,
        dist,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if success:
        pose_rvec = rvec
        pose_tvec = tvec

    return DetectionResult(
        detected=bool(payload),
        payload=payload,
        corners=image_points,
        latency_ms=latency_ms,
        pose_rvec=pose_rvec,
        pose_tvec=pose_tvec,
    )
