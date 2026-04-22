from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .config import CBIRConfig
from .database import connect_database, insert_query_log, load_index_dataframe
from .features import FeatureBundle, deserialize_feature_row, extract_feature_bundle
from .preprocessing import preprocess_image


def chi_square_distance(a: np.ndarray, b: np.ndarray) -> float:
    denom = a + b + 1e-10
    return float(0.5 * np.sum(((a - b) ** 2) / denom))


def standardized_euclidean_distance(a: np.ndarray, b: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    z_a = (a - mean) / std
    z_b = (b - mean) / std
    return float(np.linalg.norm(z_a - z_b))


def _minmax_normalize(values: list[float]) -> list[float]:
    if not values:
        return values
    arr = np.asarray(values, dtype=np.float32)
    min_val = float(arr.min())
    max_val = float(arr.max())
    if max_val - min_val < 1e-9:
        return [0.0 for _ in values]
    return ((arr - min_val) / (max_val - min_val)).astype(float).tolist()


def _blend_vectors(vectors: list[np.ndarray], weights: list[float]) -> np.ndarray:
    if not vectors:
        raise ValueError("Cannot blend an empty vector list.")
    accumulator = np.zeros_like(vectors[0], dtype=np.float32)
    total_weight = 0.0
    for vector, weight in zip(vectors, weights):
        accumulator += vector.astype(np.float32) * float(weight)
        total_weight += float(weight)
    if total_weight <= 0.0:
        return accumulator
    return (accumulator / total_weight).astype(np.float32)


@dataclass(slots=True)
class QueryMatch:
    image_id: int
    label: str
    raw_path: str
    clean_path: str
    mask_path: str
    d_hsv_global: float
    d_hsv_layout: float
    d_texture: float
    d_shape: float
    total_distance: float


@dataclass(slots=True)
class QueryResult:
    query_metadata: dict[str, Any]
    top_matches: list[QueryMatch]
    all_matches: list[QueryMatch]
    query_features: dict[str, Any]


class CBIRRetriever:
    def __init__(self, config: CBIRConfig | None = None):
        self.config = config or CBIRConfig()
        self.connection = connect_database(self.config.database_path)
        self.rows = load_index_dataframe(self.connection)
        if not self.rows:
            raise RuntimeError("Database does not contain indexed features. Run build_index() first.")
        self.feature_rows = [deserialize_feature_row(row) for row in self.rows]
        self.row_by_id = {int(row["id"]): row for row in self.rows}
        self.feature_row_by_id = {
            int(row["id"]): feature_row for row, feature_row in zip(self.rows, self.feature_rows)
        }
        self.stats = self._fit_feature_stats()
        self.orb = cv2.ORB_create(
            nfeatures=self.config.orb_nfeatures,
            scaleFactor=1.2,
            nlevels=8,
        )
        self.orb_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._orb_cache: dict[int, np.ndarray | None] = {
            int(row["id"]): self._extract_orb_descriptor_from_path(Path(row["clean_path"]))
            for row in self.rows
        }

    def close(self) -> None:
        self.connection.close()

    def _extract_orb_descriptor_from_arrays(
        self,
        rgb: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray | None:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        masked_gray = np.where(mask > 0, gray, 0).astype(np.uint8)
        mask_uint8 = (mask > 0).astype(np.uint8) * 255
        _, descriptors = self.orb.detectAndCompute(masked_gray, mask_uint8)
        return descriptors

    def _extract_orb_descriptor_from_path(self, image_path: Path) -> np.ndarray | None:
        image = Image.open(image_path).convert("RGBA")
        rgba = np.asarray(image)
        rgb = rgba[..., :3]
        mask = (rgba[..., 3] > 0).astype(np.uint8)
        return self._extract_orb_descriptor_from_arrays(rgb, mask)

    def _orb_distance(self, left: np.ndarray | None, right: np.ndarray | None) -> float:
        if left is None or right is None or len(left) < 8 or len(right) < 8:
            return 1.0

        matches = self.orb_matcher.knnMatch(left, right, k=2)
        good = 0
        total = 0
        for pair in matches:
            if len(pair) < 2:
                continue
            first, second = pair
            total += 1
            if first.distance < 0.75 * second.distance:
                good += 1

        if total == 0:
            return 1.0
        return 1.0 - (good / total)

    def _fit_feature_stats(self) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
        specs = {
            "hsv_global": ["color_moments"],
            "glcm_vec": ["glcm_stats", "hog"],
            "shape_vec": ["shape_scalar", "mask_grid", "radial_signature"],
        }
        stats: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        for group_name, feature_names in specs.items():
            stats[group_name] = {}
            for feature_name in feature_names:
                matrix = np.stack(
                    [getattr(row, group_name)[feature_name] for row in self.feature_rows],
                    axis=0,
                )
                mean = matrix.mean(axis=0)
                std = np.clip(matrix.std(axis=0), 1e-6, None)
                stats[group_name][feature_name] = (mean, std)
        return stats

    def _distance_hsv_global(self, query: FeatureBundle, candidate: FeatureBundle) -> float:
        query_group = query.hsv_global
        cand_group = candidate.hsv_global
        color_mean, color_std = self.stats["hsv_global"]["color_moments"]
        return (
            0.50 * chi_square_distance(query_group["hsv_hist"], cand_group["hsv_hist"])
            + 0.25 * chi_square_distance(query_group["lab_ab_hist"], cand_group["lab_ab_hist"])
            + 0.25 * standardized_euclidean_distance(
                query_group["color_moments"],
                cand_group["color_moments"],
                color_mean,
                color_std,
            )
        )

    def _distance_hsv_layout(self, query: FeatureBundle, candidate: FeatureBundle) -> float:
        query_group = query.hsv_layout
        cand_group = candidate.hsv_layout
        return (
            0.40 * chi_square_distance(query_group["vertical_hs"], cand_group["vertical_hs"])
            + 0.35 * chi_square_distance(query_group["horizontal_hs"], cand_group["horizontal_hs"])
            + 0.25 * chi_square_distance(query_group["quadrant_hs"], cand_group["quadrant_hs"])
        )

    def _distance_texture(self, query: FeatureBundle, candidate: FeatureBundle) -> float:
        query_hist = query.lbp_hist
        cand_hist = candidate.lbp_hist
        glcm_mean, glcm_std = self.stats["glcm_vec"]["glcm_stats"]
        hog_mean, hog_std = self.stats["glcm_vec"]["hog"]
        return (
            0.18 * chi_square_distance(query_hist["lbp_r1"], cand_hist["lbp_r1"])
            + 0.18 * chi_square_distance(query_hist["lbp_r2"], cand_hist["lbp_r2"])
            + 0.14 * chi_square_distance(
                query_hist["edge_orientation_hist"],
                cand_hist["edge_orientation_hist"],
            )
            + 0.20 * standardized_euclidean_distance(
                query.glcm_vec["glcm_stats"],
                candidate.glcm_vec["glcm_stats"],
                glcm_mean,
                glcm_std,
            )
            + 0.30 * standardized_euclidean_distance(
                query.glcm_vec["hog"],
                candidate.glcm_vec["hog"],
                hog_mean,
                hog_std,
            )
        )

    def _distance_shape(self, query: FeatureBundle, candidate: FeatureBundle) -> float:
        scalar_mean, scalar_std = self.stats["shape_vec"]["shape_scalar"]
        grid_mean, grid_std = self.stats["shape_vec"]["mask_grid"]
        radial_mean, radial_std = self.stats["shape_vec"]["radial_signature"]
        return (
            0.35 * standardized_euclidean_distance(
                query.shape_vec["shape_scalar"],
                candidate.shape_vec["shape_scalar"],
                scalar_mean,
                scalar_std,
            )
            + 0.35 * standardized_euclidean_distance(
                query.shape_vec["mask_grid"],
                candidate.shape_vec["mask_grid"],
                grid_mean,
                grid_std,
            )
            + 0.30 * standardized_euclidean_distance(
                query.shape_vec["radial_signature"],
                candidate.shape_vec["radial_signature"],
                radial_mean,
                radial_std,
            )
        )

    def _pair_distance(self, left: FeatureBundle, right: FeatureBundle) -> float:
        return (
            0.35 * self._distance_hsv_global(left, right)
            + 0.25 * self._distance_hsv_layout(left, right)
            + 0.20 * self._distance_texture(left, right)
            + 0.20 * self._distance_shape(left, right)
        )

    def _clone_match(self, match: QueryMatch, *, total_distance: float) -> QueryMatch:
        return QueryMatch(
            image_id=match.image_id,
            label=match.label,
            raw_path=match.raw_path,
            clean_path=match.clean_path,
            mask_path=match.mask_path,
            d_hsv_global=match.d_hsv_global,
            d_hsv_layout=match.d_hsv_layout,
            d_texture=match.d_texture,
            d_shape=match.d_shape,
            total_distance=float(total_distance),
        )

    def _expand_query_bundle(
        self,
        query_bundle: FeatureBundle,
        seed_matches: list[QueryMatch],
    ) -> FeatureBundle | None:
        expansion_topk = min(self.config.query_expansion_topk, len(seed_matches))
        if expansion_topk <= 0:
            return None

        candidate_bundles = [
            self.feature_row_by_id[match.image_id]
            for match in seed_matches[:expansion_topk]
            if match.image_id in self.feature_row_by_id
        ]
        if not candidate_bundles:
            return None

        bundles = [query_bundle, *candidate_bundles]
        decay = max(float(self.config.query_expansion_decay), 1e-6)
        weights = [1.0, *[decay ** idx for idx in range(1, len(bundles))]]

        def merge_group(group_name: str) -> dict[str, np.ndarray]:
            group_keys = getattr(query_bundle, group_name).keys()
            return {
                key: _blend_vectors(
                    [getattr(bundle, group_name)[key] for bundle in bundles],
                    weights,
                )
                for key in group_keys
            }

        return FeatureBundle(
            hsv_global=merge_group("hsv_global"),
            hsv_layout=merge_group("hsv_layout"),
            lbp_hist=merge_group("lbp_hist"),
            glcm_vec=merge_group("glcm_vec"),
            shape_vec=merge_group("shape_vec"),
        )

    def _select_query_expansion_seeds(self, base_matches: list[QueryMatch]) -> list[QueryMatch]:
        if not base_matches:
            return []

        pool_size = min(self.config.query_expansion_pool_size, len(base_matches))
        seed_topk = min(self.config.query_expansion_topk, pool_size)
        if pool_size <= 0 or seed_topk <= 0:
            return []

        anchor_bundle = self.feature_row_by_id[base_matches[0].image_id]
        scored_pool: list[tuple[float, QueryMatch]] = []
        for match in base_matches[:pool_size]:
            candidate_bundle = self.feature_row_by_id[match.image_id]
            scored_pool.append((self._pair_distance(anchor_bundle, candidate_bundle), match))
        scored_pool.sort(key=lambda item: item[0])
        return [match for _, match in scored_pool[:seed_topk]]

    def _rescale_tail_distances(
        self,
        tail_matches: list[QueryMatch],
        *,
        start_distance: float,
    ) -> list[QueryMatch]:
        if not tail_matches:
            return []

        normalized_tail = _minmax_normalize([match.total_distance for match in tail_matches])
        anchor = float(start_distance)
        previous = anchor
        distance_budget = max(1.0 - anchor - 1e-4, 1e-3)
        rescored: list[QueryMatch] = []
        for match, normalized in zip(tail_matches, normalized_tail):
            updated_distance = anchor + 1e-6 + float(normalized) * distance_budget
            if updated_distance <= previous:
                updated_distance = previous + 1e-6
            rescored.append(self._clone_match(match, total_distance=updated_distance))
            previous = updated_distance
        return rescored

    def _compute_base_matches(
        self,
        query_bundle: FeatureBundle,
        *,
        exclude_image_id: int | None = None,
        query_orb_descriptor: np.ndarray | None = None,
    ) -> list[QueryMatch]:
        candidates: list[dict[str, Any]] = []
        for row, candidate in zip(self.rows, self.feature_rows):
            if exclude_image_id is not None and row["id"] == exclude_image_id:
                continue
            candidates.append(
                {
                    "row": row,
                    "d_hsv_global_raw": self._distance_hsv_global(query_bundle, candidate),
                    "d_hsv_layout_raw": self._distance_hsv_layout(query_bundle, candidate),
                    "d_texture_raw": self._distance_texture(query_bundle, candidate),
                    "d_shape_raw": self._distance_shape(query_bundle, candidate),
                }
            )

        hsv_global_norm = _minmax_normalize([item["d_hsv_global_raw"] for item in candidates])
        hsv_layout_norm = _minmax_normalize([item["d_hsv_layout_raw"] for item in candidates])
        texture_norm = _minmax_normalize([item["d_texture_raw"] for item in candidates])
        shape_norm = _minmax_normalize([item["d_shape_raw"] for item in candidates])

        matches: list[QueryMatch] = []
        for item, d_hsv_global, d_hsv_layout, d_texture, d_shape in zip(
            candidates,
            hsv_global_norm,
            hsv_layout_norm,
            texture_norm,
            shape_norm,
        ):
            row = item["row"]
            total_distance = (
                0.35 * d_hsv_global
                + 0.25 * d_hsv_layout
                + 0.20 * d_texture
                + 0.20 * d_shape
            )
            matches.append(
                QueryMatch(
                    image_id=row["id"],
                    label=row["label"],
                    raw_path=row["raw_path"],
                    clean_path=row["clean_path"],
                    mask_path=row["mask_path"],
                    d_hsv_global=float(d_hsv_global),
                    d_hsv_layout=float(d_hsv_layout),
                    d_texture=float(d_texture),
                    d_shape=float(d_shape),
                    total_distance=float(total_distance),
                )
            )

        matches.sort(key=lambda item: item.total_distance)

        if query_orb_descriptor is not None and self.config.orb_rerank_topn > 0:
            rerank_topn = min(self.config.orb_rerank_topn, len(matches))
            top_matches = matches[:rerank_topn]
            base_distances = [match.total_distance for match in top_matches]
            normalized_base = _minmax_normalize(base_distances)
            reranked: list[tuple[float, QueryMatch]] = []
            orb_weight = self.config.orb_rerank_weight
            for base_distance, match in zip(normalized_base, top_matches):
                orb_distance = self._orb_distance(query_orb_descriptor, self._orb_cache.get(match.image_id))
                blended = (1.0 - orb_weight) * base_distance + orb_weight * orb_distance
                reranked.append((blended, match))

            reranked.sort(key=lambda item: item[0])
            reranked_matches: list[QueryMatch] = []
            for blended, match in reranked:
                reranked_matches.append(
                    QueryMatch(
                        image_id=match.image_id,
                        label=match.label,
                        raw_path=match.raw_path,
                        clean_path=match.clean_path,
                        mask_path=match.mask_path,
                        d_hsv_global=match.d_hsv_global,
                        d_hsv_layout=match.d_hsv_layout,
                        d_texture=match.d_texture,
                        d_shape=match.d_shape,
                        total_distance=float(blended),
                    )
                )
            matches = reranked_matches + matches[rerank_topn:]

        return matches

    def _apply_query_expansion(
        self,
        query_bundle: FeatureBundle,
        base_matches: list[QueryMatch],
        *,
        exclude_image_id: int | None = None,
        query_orb_descriptor: np.ndarray | None = None,
    ) -> list[QueryMatch]:
        if not self.config.query_expansion_enabled or not base_matches:
            return base_matches

        freeze_topn = min(self.config.query_expansion_freeze_topn, len(base_matches))
        seed_matches = self._select_query_expansion_seeds(base_matches)
        expanded_bundle = self._expand_query_bundle(query_bundle, seed_matches)
        if expanded_bundle is None:
            return base_matches

        reranked_matches = self._compute_base_matches(
            expanded_bundle,
            exclude_image_id=exclude_image_id,
            query_orb_descriptor=query_orb_descriptor,
        )
        if freeze_topn <= 0:
            return reranked_matches

        frozen_matches = base_matches[:freeze_topn]
        frozen_ids = {match.image_id for match in frozen_matches}
        reranked_tail = [match for match in reranked_matches if match.image_id not in frozen_ids]
        rescored_tail = self._rescale_tail_distances(
            reranked_tail,
            start_distance=frozen_matches[-1].total_distance,
        )
        return frozen_matches + rescored_tail

    def _compute_matches(
        self,
        query_bundle: FeatureBundle,
        *,
        exclude_image_id: int | None = None,
        query_orb_descriptor: np.ndarray | None = None,
    ) -> list[QueryMatch]:
        base_matches = self._compute_base_matches(
            query_bundle,
            exclude_image_id=exclude_image_id,
            query_orb_descriptor=query_orb_descriptor,
        )
        return self._apply_query_expansion(
            query_bundle,
            base_matches,
            exclude_image_id=exclude_image_id,
            query_orb_descriptor=query_orb_descriptor,
        )

    def query_path(self, query_path: str | Path, top_k: int | None = None) -> QueryResult:
        query_path = Path(query_path)
        top_k = top_k or self.config.query_top_k
        prep = preprocess_image(query_path, config=self.config, image_index=999999)
        if not prep.curated_ok:
            raise ValueError(f"Query image does not pass curation checks: {prep.notes}")

        bundle = extract_feature_bundle(prep.standardized_rgb, prep.mask, config=self.config)
        resolved_query = query_path.resolve() if query_path.exists() else query_path
        exclude_image_id = None
        for row in self.rows:
            candidate_path = Path(row["raw_path"])
            if candidate_path.exists() and candidate_path.resolve() == resolved_query:
                exclude_image_id = int(row["id"])
                break

        query_orb_descriptor = self._extract_orb_descriptor_from_arrays(prep.standardized_rgb, prep.mask)
        matches = self._compute_matches(
            bundle,
            exclude_image_id=exclude_image_id,
            query_orb_descriptor=query_orb_descriptor,
        )
        top_matches = matches[:top_k]

        insert_query_log(
            self.connection,
            query_path=str(query_path.as_posix()),
            top5_ids=[match.image_id for match in top_matches[:5]],
            component_scores=[
                {
                    "image_id": match.image_id,
                    "label": match.label,
                    "d_hsv_global": match.d_hsv_global,
                    "d_hsv_layout": match.d_hsv_layout,
                    "d_texture": match.d_texture,
                    "d_shape": match.d_shape,
                }
                for match in top_matches[:5]
            ],
            total_scores=[
                {
                    "image_id": match.image_id,
                    "label": match.label,
                    "total_distance": match.total_distance,
                }
                for match in top_matches[:5]
            ],
            created_at=datetime.now().isoformat(timespec="seconds"),
        )
        self.connection.commit()

        return QueryResult(
            query_metadata=prep.to_metadata(),
            top_matches=top_matches,
            all_matches=matches,
            query_features=bundle.as_serializable(),
        )

    def query_by_image_id(self, image_id: int, top_k: int | None = None) -> QueryResult:
        top_k = top_k or self.config.query_top_k
        row = self.row_by_id.get(image_id)
        if row is None:
            raise KeyError(f"image_id={image_id} not found in index.")
        bundle = self.feature_row_by_id[image_id]
        matches = self._compute_matches(
            bundle,
            exclude_image_id=image_id,
            query_orb_descriptor=self._orb_cache.get(image_id),
        )
        return QueryResult(
            query_metadata=row,
            top_matches=matches[:top_k],
            all_matches=matches,
            query_features=bundle.as_serializable(),
        )
