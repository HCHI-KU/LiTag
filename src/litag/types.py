from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    image_path: Path
    distance_m: float
    angle_deg: float
    lighting: str
    blur: bool


@dataclass
class DetectionResult:
    detected: bool
    payload: str
    corners: np.ndarray | None
    latency_ms: float
    pose_rvec: np.ndarray | None = None
    pose_tvec: np.ndarray | None = None


@dataclass
class EvaluationRow:
    sample_id: str
    pipeline: str
    detected: bool
    latency_ms: float
    payload: str
    distance_m: float
    angle_deg: float
    lighting: str
    blur: bool


@dataclass
class VideoFrameRow:
    frame_index: int
    timestamp_sec: float
    pipeline: str
    corners_found: bool
    decoded: bool
    payload: str
    latency_ms: float
    pose_tx_m: float | None = None
    pose_ty_m: float | None = None
    pose_tz_m: float | None = None
