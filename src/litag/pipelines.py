from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

from litag.config import ClassicalConfig, ExperimentConfig, GeometryConfig, PipelineName

Image = np.ndarray
PreprocessFn = Callable[[Image], Image]


def _to_grayscale(image: Image) -> Image:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def baseline_pipeline(_: ExperimentConfig) -> PreprocessFn:
    return lambda image: image.copy()


def classical_pipeline(config: ExperimentConfig) -> PreprocessFn:
    cfg: ClassicalConfig = config.classical

    def run(image: Image) -> Image:
        gray = _to_grayscale(image)
        clahe = cv2.createCLAHE(
            clipLimit=cfg.clahe_clip_limit,
            tileGridSize=(cfg.clahe_grid_size, cfg.clahe_grid_size),
        )
        enhanced = clahe.apply(gray)
        filtered = cv2.bilateralFilter(
            enhanced,
            d=cfg.bilateral_d,
            sigmaColor=cfg.bilateral_sigma_color,
            sigmaSpace=cfg.bilateral_sigma_space,
        )
        _, otsu = cv2.threshold(
            filtered,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        return otsu

    return run


def _order_quad(points: np.ndarray) -> np.ndarray:
    pts = points.reshape(4, 2).astype(np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(sums)]
    ordered[2] = pts[np.argmax(sums)]
    ordered[1] = pts[np.argmin(diffs)]
    ordered[3] = pts[np.argmax(diffs)]
    return ordered


def _find_quad_candidate(image: Image) -> np.ndarray | None:
    gray = _to_grayscale(image)
    edges = cv2.Canny(gray, threshold1=100, threshold2=200)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:20]
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4:
            return _order_quad(approx)
    return None


def _warp(image: Image, quad: np.ndarray, geometry: GeometryConfig) -> Image:
    ordered = _order_quad(quad)
    size = geometry.target_size
    dst = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(ordered, dst)
    return cv2.warpPerspective(image, matrix, (size, size))


def classical_geo_pipeline(config: ExperimentConfig) -> PreprocessFn:
    classical = classical_pipeline(config)

    def run(image: Image) -> Image:
        processed = classical(image)
        quad = _find_quad_candidate(processed)
        if quad is None:
            return processed
        return _warp(processed, quad, config.geometry)

    return run


def sr_augmented_pipeline(config: ExperimentConfig) -> PreprocessFn:
    classical_geo = classical_geo_pipeline(config)

    def run(image: Image) -> Image:
        processed = classical_geo(image)
        return cv2.resize(
            processed,
            None,
            fx=2.0,
            fy=2.0,
            interpolation=cv2.INTER_CUBIC,
        )

    return run


PIPELINE_BUILDERS: dict[PipelineName, Callable[[ExperimentConfig], PreprocessFn]] = {
    PipelineName.BASELINE: baseline_pipeline,
    PipelineName.CLASSICAL: classical_pipeline,
    PipelineName.CLASSICAL_GEO: classical_geo_pipeline,
    PipelineName.SR_AUGMENTED: sr_augmented_pipeline,
}


def build_pipeline(name: PipelineName, config: ExperimentConfig) -> PreprocessFn:
    try:
        builder = PIPELINE_BUILDERS[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported pipeline: {name}") from exc
    return builder(config)
