from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class CBIRConfig:
    """Central configuration for the CBIR pipeline."""

    dataset_dir: Path = Path("image")
    artifacts_dir: Path = Path("artifacts")
    clean_dirname: str = "clean_images"
    mask_dirname: str = "masks"
    database_name: str = "animals_cbir.sqlite"
    report_name: str = "dataset_report.json"
    review_csv_name: str = "manual_review.csv"
    curated_csv_name: str = "curation_summary.csv"
    canvas_size: int = 256
    rembg_alpha_threshold: int = 12
    foreground_crop_padding_ratio: float = 0.06
    min_blur_variance: float = 20.0
    min_mask_area_ratio: float = 0.03
    max_mask_area_ratio: float = 0.82
    max_connected_components: int = 3
    border_touch_ratio_limit: float = 0.25
    min_bbox_area_ratio: float = 0.06
    max_bbox_area_ratio: float = 0.92
    min_foreground_pixels_for_features: int = 600
    hsv_global_bins: tuple[int, int, int] = (8, 4, 4)
    hsv_layout_bins: tuple[int, int] = (8, 4)
    lbp_points: int = 16
    lbp_radius: int = 2
    glcm_levels: int = 32
    mask_grid_size: int = 6
    radial_signature_bins: int = 36
    hog_image_size: int = 64
    orb_nfeatures: int = 300
    orb_rerank_topn: int = 30
    orb_rerank_weight: float = 0.25
    query_expansion_enabled: bool = True
    query_expansion_topk: int = 5
    query_expansion_decay: float = 0.8
    query_expansion_freeze_topn: int = 5
    query_expansion_pool_size: int = 12
    query_top_k: int = 5
    texture_lbp_weight: float = 0.5
    texture_glcm_weight: float = 0.5

    @property
    def clean_dir(self) -> Path:
        return self.artifacts_dir / self.clean_dirname

    @property
    def mask_dir(self) -> Path:
        return self.artifacts_dir / self.mask_dirname

    @property
    def database_path(self) -> Path:
        return self.artifacts_dir / self.database_name

    @property
    def report_path(self) -> Path:
        return self.artifacts_dir / self.report_name

    @property
    def review_csv_path(self) -> Path:
        return self.artifacts_dir / self.review_csv_name

    @property
    def curated_csv_path(self) -> Path:
        return self.artifacts_dir / self.curated_csv_name

    def ensure_directories(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.clean_dir.mkdir(parents=True, exist_ok=True)
        self.mask_dir.mkdir(parents=True, exist_ok=True)
