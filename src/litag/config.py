from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class PipelineName(str, Enum):
    BASELINE = "baseline"
    CLASSICAL = "classical"
    CLASSICAL_GEO = "classical_geo"
    SR_AUGMENTED = "sr_augmented"


@dataclass(frozen=True)
class ClassicalConfig:
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8
    bilateral_d: int = 7
    bilateral_sigma_color: int = 50
    bilateral_sigma_space: int = 50


@dataclass(frozen=True)
class GeometryConfig:
    target_size: int = 512


@dataclass(frozen=True)
class ExperimentConfig:
    qr_size_m: float = 0.21
    classical: ClassicalConfig = ClassicalConfig()
    geometry: GeometryConfig = GeometryConfig()
