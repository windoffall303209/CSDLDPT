from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from rembg import new_session, remove

from .config import CBIRConfig

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".bmp"}


@dataclass(slots=True)
class PreprocessResult:
    label: str
    raw_path: str
    clean_path: str
    mask_path: str
    width: int
    height: int
    format: str
    curated_ok: bool
    notes: str
    blur_variance: float
    mask_area_ratio: float
    bbox_area_ratio: float
    border_touch_ratio: float
    num_components: int
    foreground_pixels: int
    standardized_rgb: np.ndarray
    mask: np.ndarray
    bbox: tuple[int, int, int, int] | None

    def to_metadata(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("standardized_rgb")
        payload.pop("mask")
        payload.pop("bbox")
        return payload


def iter_image_paths(dataset_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in dataset_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _load_image_rgb(path: Path) -> tuple[np.ndarray, int, int, str, bool]:
    with Image.open(path) as pil_img:
        pil_img.load()
        img_format = pil_img.format or path.suffix.upper().lstrip(".")
        has_alpha = "A" in pil_img.getbands()
        rgb = pil_img.convert("RGB")
        width, height = rgb.size
        arr = np.asarray(rgb)
    return arr, width, height, img_format, has_alpha


def _contain_on_canvas(image: np.ndarray, canvas_size: int, background: tuple[int, ...]) -> np.ndarray:
    height, width = image.shape[:2]
    channels = image.shape[2]
    scale = min(canvas_size / width, canvas_size / height)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((canvas_size, canvas_size, channels), dtype=np.uint8)
    for channel_idx, value in enumerate(background):
        canvas[..., channel_idx] = value
    x0 = (canvas_size - new_w) // 2
    y0 = (canvas_size - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def standardize_to_square(rgb: np.ndarray, canvas_size: int) -> np.ndarray:
    return _contain_on_canvas(rgb, canvas_size, background=(255, 255, 255))


def compute_blur_variance(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


@lru_cache(maxsize=1)
def _get_rembg_session():
    return new_session()


def _clean_binary_mask(binary_mask: np.ndarray) -> np.ndarray:
    kernel = np.ones((3, 3), np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        contour = max(contours, key=cv2.contourArea)
        clean_mask = np.zeros_like(binary_mask)
        cv2.drawContours(clean_mask, [contour], -1, 1, thickness=cv2.FILLED)
        binary_mask = clean_mask
    return binary_mask


def remove_background_rembg(rgb: np.ndarray, config: CBIRConfig) -> tuple[np.ndarray, np.ndarray]:
    pil_image = Image.fromarray(rgb)
    rgba = remove(pil_image, session=_get_rembg_session()).convert("RGBA")
    rgba_np = np.array(rgba, copy=True)
    alpha = rgba_np[..., 3]
    binary_mask = (alpha >= config.rembg_alpha_threshold).astype(np.uint8)
    binary_mask = _clean_binary_mask(binary_mask)
    rgba_np[..., 3] = (binary_mask * 255).astype(np.uint8)
    return rgba_np, binary_mask


def _mask_stats(mask: np.ndarray) -> dict[str, Any]:
    foreground_pixels = int(mask.sum())
    total_pixels = int(mask.size)
    area_ratio = foreground_pixels / total_pixels if total_pixels else 0.0

    components = cv2.connectedComponentsWithStats(mask, connectivity=8)
    num_labels, _, stats, _ = components
    component_areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_labels)]
    large_components = [area for area in component_areas if area >= 0.02 * total_pixels]
    num_components = len(large_components)

    coords = np.argwhere(mask > 0)
    bbox = None
    bbox_area_ratio = 0.0
    border_touch_ratio = 0.0
    if coords.size:
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0)
        bbox = (int(x0), int(y0), int(x1), int(y1))
        bbox_area_ratio = ((x1 - x0 + 1) * (y1 - y0 + 1)) / total_pixels
        border_pixels = int(mask[0, :].sum() + mask[-1, :].sum() + mask[:, 0].sum() + mask[:, -1].sum())
        perimeter = (mask.shape[0] * 2 + mask.shape[1] * 2)
        border_touch_ratio = border_pixels / perimeter if perimeter else 0.0

    return {
        "foreground_pixels": foreground_pixels,
        "mask_area_ratio": float(area_ratio),
        "bbox": bbox,
        "bbox_area_ratio": float(bbox_area_ratio),
        "border_touch_ratio": float(border_touch_ratio),
        "num_components": num_components,
    }


def _crop_to_foreground(
    rgba: np.ndarray,
    mask: np.ndarray,
    *,
    padding_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    coords = np.argwhere(mask > 0)
    if coords.size == 0:
        return rgba, mask

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)
    height, width = mask.shape
    pad_y = max(2, int(round((y1 - y0 + 1) * padding_ratio)))
    pad_x = max(2, int(round((x1 - x0 + 1) * padding_ratio)))
    x0 = max(0, x0 - pad_x)
    y0 = max(0, y0 - pad_y)
    x1 = min(width - 1, x1 + pad_x)
    y1 = min(height - 1, y1 + pad_y)
    return rgba[y0 : y1 + 1, x0 : x1 + 1], mask[y0 : y1 + 1, x0 : x1 + 1]


def _standardize_foreground_rgba(
    rgba: np.ndarray,
    mask: np.ndarray,
    *,
    config: CBIRConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cropped_rgba, cropped_mask = _crop_to_foreground(
        rgba,
        mask,
        padding_ratio=config.foreground_crop_padding_ratio,
    )
    square_rgba = _contain_on_canvas(
        cropped_rgba,
        config.canvas_size,
        background=(0, 0, 0, 0),
    )
    square_mask = (square_rgba[..., 3] >= config.rembg_alpha_threshold).astype(np.uint8)
    square_mask = _clean_binary_mask(square_mask)
    square_rgba[..., 3] = (square_mask * 255).astype(np.uint8)
    square_rgb = square_rgba[..., :3].copy()
    square_rgb[square_mask == 0] = 0
    return square_rgba, square_rgb, square_mask


def _compute_subject_blur(rgb: np.ndarray, mask: np.ndarray) -> float:
    coords = np.argwhere(mask > 0)
    if coords.size == 0:
        return 0.0
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)
    crop = rgb[y0 : y1 + 1, x0 : x1 + 1]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def assess_quality(
    *,
    config: CBIRConfig,
    has_alpha: bool,
    blur_variance: float,
    mask_stats: dict[str, Any],
) -> tuple[bool, list[str]]:
    notes: list[str] = []
    curated_ok = True

    if has_alpha:
        notes.append("source_has_alpha")

    if blur_variance < config.min_blur_variance:
        curated_ok = False
        notes.append("too_blurry")

    area_ratio = mask_stats["mask_area_ratio"]
    if not (config.min_mask_area_ratio <= area_ratio <= config.max_mask_area_ratio):
        curated_ok = False
        notes.append("mask_area_outlier")

    bbox_area_ratio = mask_stats["bbox_area_ratio"]
    if not (config.min_bbox_area_ratio <= bbox_area_ratio <= config.max_bbox_area_ratio):
        curated_ok = False
        notes.append("bbox_area_outlier")

    if mask_stats["num_components"] > config.max_connected_components:
        curated_ok = False
        notes.append("multiple_large_components")

    if mask_stats["border_touch_ratio"] > config.border_touch_ratio_limit:
        curated_ok = False
        notes.append("possible_crop_touching_border")

    if mask_stats["foreground_pixels"] < config.min_foreground_pixels_for_features:
        curated_ok = False
        notes.append("foreground_too_small")

    return curated_ok, notes


def save_clean_and_mask(
    result: PreprocessResult,
    *,
    config: CBIRConfig,
    image_index: int,
) -> tuple[str, str]:
    stem = f"{image_index:04d}_{result.label}"
    clean_path = config.clean_dir / f"{stem}.png"
    mask_path = config.mask_dir / f"{stem}.png"
    rgba = np.dstack(
        [
            result.standardized_rgb,
            (result.mask * 255).astype(np.uint8),
        ]
    )
    Image.fromarray(rgba, mode="RGBA").save(clean_path)
    Image.fromarray((result.mask * 255).astype(np.uint8)).save(mask_path)
    return str(clean_path.as_posix()), str(mask_path.as_posix())


def preprocess_image(path: Path, config: CBIRConfig, image_index: int) -> PreprocessResult:
    rgb, width, height, img_format, has_alpha = _load_image_rgb(path)
    removed_rgba, source_mask = remove_background_rembg(rgb, config=config)
    standardized_rgba, standardized_rgb, mask = _standardize_foreground_rgba(
        removed_rgba,
        source_mask,
        config=config,
    )
    blur_variance = _compute_subject_blur(standardized_rgb, mask)
    mask_stats = _mask_stats(source_mask)
    curated_ok, notes = assess_quality(
        config=config,
        has_alpha=has_alpha,
        blur_variance=blur_variance,
        mask_stats=mask_stats,
    )

    result = PreprocessResult(
        label=path.parent.name,
        raw_path=str(path.as_posix()),
        clean_path="",
        mask_path="",
        width=width,
        height=height,
        format=img_format,
        curated_ok=curated_ok,
        notes=";".join(notes),
        blur_variance=blur_variance,
        mask_area_ratio=mask_stats["mask_area_ratio"],
        bbox_area_ratio=mask_stats["bbox_area_ratio"],
        border_touch_ratio=mask_stats["border_touch_ratio"],
        num_components=mask_stats["num_components"],
        foreground_pixels=mask_stats["foreground_pixels"],
        standardized_rgb=standardized_rgb,
        mask=mask,
        bbox=mask_stats["bbox"],
    )
    clean_path, mask_path = save_clean_and_mask(result, config=config, image_index=image_index)
    result.clean_path = clean_path
    result.mask_path = mask_path
    return result
