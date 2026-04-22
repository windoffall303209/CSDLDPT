from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

from .config import CBIRConfig


def _safe_normalize(hist: np.ndarray) -> np.ndarray:
    hist = hist.astype(np.float32)
    denom = hist.sum()
    if denom <= 0:
        return hist
    return hist / denom


def _serialize_nested(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.astype(float).tolist()
    if isinstance(value, dict):
        return {key: _serialize_nested(item) for key, item in value.items()}
    return value


def _deserialize_nested(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _deserialize_nested(item) for key, item in value.items()}
    if isinstance(value, list):
        return np.asarray(value, dtype=np.float32)
    return value


def _foreground_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    coords = np.argwhere(mask > 0)
    if coords.size == 0:
        return (0, 0, mask.shape[1] - 1, mask.shape[0] - 1)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)
    return int(x0), int(y0), int(x1), int(y1)


def _masked_pixels(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    pixels = image[mask > 0]
    if pixels.size == 0:
        return np.zeros((1, image.shape[-1]), dtype=np.float32)
    return pixels.astype(np.float32)


def _masked_color_moments(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    stacked = np.concatenate(
        [
            _masked_pixels(rgb, mask),
            _masked_pixels(hsv, mask),
            _masked_pixels(lab, mask),
        ],
        axis=1,
    )
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    skew = np.mean(((stacked - mean) / (std + 1e-6)) ** 3, axis=0)
    return np.concatenate([mean, std, skew]).astype(np.float32)


def _calc_hist(hsv_or_lab: np.ndarray, channels: list[int], mask: np.ndarray, bins: list[int], ranges: list[int]) -> np.ndarray:
    hist = cv2.calcHist(
        [hsv_or_lab],
        channels,
        (mask * 255).astype(np.uint8),
        bins,
        ranges,
    )
    return _safe_normalize(hist.flatten())


def extract_hsv_global(rgb: np.ndarray, mask: np.ndarray, bins: tuple[int, int, int]) -> dict[str, np.ndarray]:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    return {
        "hsv_hist": _calc_hist(hsv, [0, 1, 2], mask, list(bins), [0, 180, 0, 256, 0, 256]),
        "lab_ab_hist": _calc_hist(lab, [1, 2], mask, [8, 8], [0, 256, 0, 256]),
        "color_moments": _masked_color_moments(rgb, mask),
    }


def _extract_strip_hs_hist(
    hsv: np.ndarray,
    mask: np.ndarray,
    *,
    bins: tuple[int, int],
    parts: int,
    vertical: bool,
) -> np.ndarray:
    x0, y0, x1, y1 = _foreground_bbox(mask)
    bbox_hsv = hsv[y0 : y1 + 1, x0 : x1 + 1]
    bbox_mask = mask[y0 : y1 + 1, x0 : x1 + 1]

    axis_len = bbox_hsv.shape[1] if vertical else bbox_hsv.shape[0]
    edges = np.linspace(0, axis_len, num=parts + 1, dtype=int)
    histograms: list[np.ndarray] = []
    for start, end in zip(edges[:-1], edges[1:]):
        if end <= start:
            histograms.append(np.zeros((bins[0] * bins[1],), dtype=np.float32))
            continue
        if vertical:
            region_hsv = bbox_hsv[:, start:end]
            region_mask = bbox_mask[:, start:end]
        else:
            region_hsv = bbox_hsv[start:end, :]
            region_mask = bbox_mask[start:end, :]
        histograms.append(
            _calc_hist(region_hsv, [0, 1], region_mask, list(bins), [0, 180, 0, 256])
        )
    return np.concatenate(histograms).astype(np.float32)


def _extract_quadrant_hs_hist(hsv: np.ndarray, mask: np.ndarray, bins: tuple[int, int]) -> np.ndarray:
    x0, y0, x1, y1 = _foreground_bbox(mask)
    bbox_hsv = hsv[y0 : y1 + 1, x0 : x1 + 1]
    bbox_mask = mask[y0 : y1 + 1, x0 : x1 + 1]
    h, w = bbox_hsv.shape[:2]
    ys = [0, h // 2, h]
    xs = [0, w // 2, w]
    histograms: list[np.ndarray] = []
    for yi in range(2):
        for xi in range(2):
            region_hsv = bbox_hsv[ys[yi] : ys[yi + 1], xs[xi] : xs[xi + 1]]
            region_mask = bbox_mask[ys[yi] : ys[yi + 1], xs[xi] : xs[xi + 1]]
            histograms.append(
                _calc_hist(region_hsv, [0, 1], region_mask, list(bins), [0, 180, 0, 256])
            )
    return np.concatenate(histograms).astype(np.float32)


def extract_hsv_layout(rgb: np.ndarray, mask: np.ndarray, bins: tuple[int, int]) -> dict[str, np.ndarray]:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return {
        "vertical_hs": _extract_strip_hs_hist(hsv, mask, bins=bins, parts=3, vertical=True),
        "horizontal_hs": _extract_strip_hs_hist(hsv, mask, bins=bins, parts=3, vertical=False),
        "quadrant_hs": _extract_quadrant_hs_hist(hsv, mask, bins=bins),
    }


def _lbp_hist(gray: np.ndarray, mask: np.ndarray, points: int, radius: int) -> np.ndarray:
    lbp = local_binary_pattern(gray, P=points, R=radius, method="uniform")
    values = lbp[mask > 0]
    n_bins = points + 2
    hist, _ = np.histogram(values, bins=np.arange(n_bins + 1), range=(0, n_bins))
    return _safe_normalize(hist)


def _edge_orientation_hist(gray: np.ndarray, mask: np.ndarray, bins: int = 12) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    orientation = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    weights = magnitude[mask > 0]
    angles = orientation[mask > 0]
    hist, _ = np.histogram(angles, bins=bins, range=(0, 180), weights=weights)
    return _safe_normalize(hist)


def extract_lbp_hist(rgb: np.ndarray, mask: np.ndarray, config: CBIRConfig) -> dict[str, np.ndarray]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return {
        "lbp_r1": _lbp_hist(gray, mask, points=8, radius=1),
        "lbp_r2": _lbp_hist(gray, mask, points=config.lbp_points, radius=config.lbp_radius),
        "edge_orientation_hist": _edge_orientation_hist(gray, mask, bins=12),
    }


def _glcm_props(gray: np.ndarray, mask: np.ndarray, levels: int) -> np.ndarray:
    x0, y0, x1, y1 = _foreground_bbox(mask)
    crop_gray = gray[y0 : y1 + 1, x0 : x1 + 1]
    crop_mask = mask[y0 : y1 + 1, x0 : x1 + 1]
    quantized = np.floor(crop_gray.astype(np.float32) / 256 * levels).astype(np.uint8)
    quantized = np.clip(quantized, 0, levels - 1)
    quantized = np.where(crop_mask > 0, quantized, 0).astype(np.uint8)
    features: list[float] = []
    distances = [1, 2, 4]
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    props = ["contrast", "homogeneity", "energy", "correlation", "dissimilarity"]
    for distance in distances:
        glcm = graycomatrix(
            quantized,
            distances=[distance],
            angles=angles,
            levels=levels,
            symmetric=True,
            normed=True,
        )
        for prop in props:
            features.append(float(graycoprops(glcm, prop).mean()))
    return np.asarray(features, dtype=np.float32)


def _hog_descriptor(gray: np.ndarray, mask: np.ndarray, image_size: int) -> np.ndarray:
    x0, y0, x1, y1 = _foreground_bbox(mask)
    crop_gray = gray[y0 : y1 + 1, x0 : x1 + 1]
    crop_mask = mask[y0 : y1 + 1, x0 : x1 + 1].astype(np.uint8)
    crop_gray = np.where(crop_mask > 0, crop_gray, 0).astype(np.uint8)
    resized = cv2.resize(crop_gray, (image_size, image_size), interpolation=cv2.INTER_AREA)
    descriptor = hog(
        resized,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=False,
        feature_vector=True,
    )
    return descriptor.astype(np.float32)


def extract_glcm_vec(rgb: np.ndarray, mask: np.ndarray, config: CBIRConfig) -> dict[str, np.ndarray]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return {
        "glcm_stats": _glcm_props(gray, mask, config.glcm_levels),
        "hog": _hog_descriptor(gray, mask, config.hog_image_size),
    }


def _shape_scalars(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros((16,), dtype=np.float32)

    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    x, y, w, h = cv2.boundingRect(contour)
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    rect_area = float(w * h)
    perimeter = float(cv2.arcLength(contour, True))
    hull_perimeter = float(cv2.arcLength(hull, True))
    mask_area = float(mask.shape[0] * mask.shape[1])
    moments = cv2.moments(contour)

    area_ratio = area / mask_area if mask_area else 0.0
    aspect_ratio = w / h if h else 0.0
    extent = area / rect_area if rect_area else 0.0
    solidity = area / hull_area if hull_area else 0.0
    compactness = (perimeter ** 2) / (4 * np.pi * area) if area else 0.0
    equivalent_diameter = np.sqrt(4 * area / np.pi) / max(mask.shape) if area else 0.0
    convexity = hull_perimeter / perimeter if perimeter else 0.0
    ellipse_eccentricity = 0.0
    ellipse_angle = 0.0
    if len(contour) >= 5:
        (_, _), (major, minor), angle = cv2.fitEllipse(contour)
        major_axis = max(major, minor)
        minor_axis = min(major, minor)
        ellipse_eccentricity = np.sqrt(max(0.0, 1.0 - (minor_axis ** 2) / (major_axis ** 2 + 1e-6)))
        ellipse_angle = angle / 180.0

    hu = cv2.HuMoments(moments).flatten()
    hu = np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    return np.asarray(
        [
            area_ratio,
            aspect_ratio,
            extent,
            solidity,
            compactness,
            equivalent_diameter,
            convexity,
            ellipse_eccentricity,
            ellipse_angle,
            *hu.tolist(),
        ],
        dtype=np.float32,
    )


def _mask_grid(mask: np.ndarray, grid_size: int) -> np.ndarray:
    x0, y0, x1, y1 = _foreground_bbox(mask)
    crop_mask = mask[y0 : y1 + 1, x0 : x1 + 1].astype(np.uint8) * 255
    resized = cv2.resize(crop_mask, (grid_size, grid_size), interpolation=cv2.INTER_AREA)
    return (resized.astype(np.float32) / 255.0).flatten()


def _radial_signature(mask: np.ndarray, bins: int) -> np.ndarray:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((bins,), dtype=np.float32)
    contour_points = max(contours, key=cv2.contourArea)
    contour = contour_points.reshape(-1, 2).astype(np.float32)
    moments = cv2.moments(contour_points)
    if abs(moments["m00"]) < 1e-6:
        cx, cy = contour.mean(axis=0)
    else:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
    dx = contour[:, 0] - cx
    dy = contour[:, 1] - cy
    radii = np.sqrt(dx ** 2 + dy ** 2)
    angles = (np.arctan2(dy, dx) + 2 * np.pi) % (2 * np.pi)
    signature = np.zeros((bins,), dtype=np.float32)
    counts = np.zeros((bins,), dtype=np.int32)
    bin_ids = np.floor(angles / (2 * np.pi) * bins).astype(int)
    bin_ids = np.clip(bin_ids, 0, bins - 1)
    for idx, radius in zip(bin_ids, radii):
        signature[idx] += float(radius)
        counts[idx] += 1
    nonzero = counts > 0
    signature[nonzero] /= counts[nonzero]
    if np.any(nonzero):
        max_val = signature[nonzero].max()
        if max_val > 0:
            signature /= max_val
    return signature


@dataclass(slots=True)
class FeatureBundle:
    hsv_global: dict[str, np.ndarray]
    hsv_layout: dict[str, np.ndarray]
    lbp_hist: dict[str, np.ndarray]
    glcm_vec: dict[str, np.ndarray]
    shape_vec: dict[str, np.ndarray]

    def as_serializable(self) -> dict[str, Any]:
        return {
            "hsv_global": _serialize_nested(self.hsv_global),
            "hsv_layout": _serialize_nested(self.hsv_layout),
            "lbp_hist": _serialize_nested(self.lbp_hist),
            "glcm_vec": _serialize_nested(self.glcm_vec),
            "shape_vec": _serialize_nested(self.shape_vec),
        }


def extract_shape_vec(mask: np.ndarray, config: CBIRConfig) -> dict[str, np.ndarray]:
    return {
        "shape_scalar": _shape_scalars(mask),
        "mask_grid": _mask_grid(mask, config.mask_grid_size),
        "radial_signature": _radial_signature(mask, config.radial_signature_bins),
    }


def extract_feature_bundle(rgb: np.ndarray, mask: np.ndarray, config: CBIRConfig) -> FeatureBundle:
    return FeatureBundle(
        hsv_global=extract_hsv_global(rgb, mask, config.hsv_global_bins),
        hsv_layout=extract_hsv_layout(rgb, mask, config.hsv_layout_bins),
        lbp_hist=extract_lbp_hist(rgb, mask, config),
        glcm_vec=extract_glcm_vec(rgb, mask, config),
        shape_vec=extract_shape_vec(mask, config),
    )


def deserialize_feature_row(row: dict[str, Any]) -> FeatureBundle:
    return FeatureBundle(
        hsv_global=_deserialize_nested(row["hsv_global"]),
        hsv_layout=_deserialize_nested(row["hsv_layout"]),
        lbp_hist=_deserialize_nested(row["lbp_hist"]),
        glcm_vec=_deserialize_nested(row["glcm_vec"]),
        shape_vec=_deserialize_nested(row["shape_vec"]),
    )
