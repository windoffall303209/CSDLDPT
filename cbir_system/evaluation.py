from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from .config import CBIRConfig
from .retrieval import CBIRRetriever


def average_precision(relevance: list[int], k: int | None = None) -> float:
    if k is not None:
        relevance = relevance[:k]
    hits = 0
    precision_sum = 0.0
    for idx, rel in enumerate(relevance, start=1):
        if rel:
            hits += 1
            precision_sum += hits / idx
    if hits == 0:
        return 0.0
    return precision_sum / hits


def _score_summary(scores: list[float]) -> dict[str, float | int]:
    if not scores:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    array = np.asarray(scores, dtype=np.float32)
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "std": float(array.std()),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def evaluate_map(
    config: CBIRConfig | None = None,
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    retriever = CBIRRetriever(config=config)
    try:
        ap_full_scores: list[float] = []
        ap_at_k_scores: list[float] = []
        by_label_full: dict[str, list[float]] = defaultdict(list)
        by_label_at_k: dict[str, list[float]] = defaultdict(list)
        per_image_ap: list[dict[str, Any]] = []

        for row in retriever.rows:
            result = retriever.query_by_image_id(row["id"], top_k=top_k)
            relevance = [1 if match.label == row["label"] else 0 for match in result.all_matches]
            ap_full = average_precision(relevance)
            ap_at_k = average_precision(relevance, k=top_k)
            ap_full_scores.append(ap_full)
            ap_at_k_scores.append(ap_at_k)
            by_label_full[row["label"]].append(ap_full)
            by_label_at_k[row["label"]].append(ap_at_k)
            per_image_ap.append(
                {
                    "image_id": int(row["id"]),
                    "label": str(row["label"]),
                    "raw_path": str(row["raw_path"]),
                    "clean_path": str(row["clean_path"]),
                    "ap_full": float(ap_full),
                    f"ap@{top_k}": float(ap_at_k),
                }
            )

        per_species_summary_full = {
            label: _score_summary(scores)
            for label, scores in sorted(by_label_full.items())
        }
        per_species_summary_at_k = {
            label: _score_summary(scores)
            for label, scores in sorted(by_label_at_k.items())
        }

        metrics = {
            "mAP_full": float(np.mean(ap_full_scores)) if ap_full_scores else 0.0,
            f"mAP@{top_k}": float(np.mean(ap_at_k_scores)) if ap_at_k_scores else 0.0,
            "per_label_mAP_full": {
                label: float(np.mean(scores)) for label, scores in sorted(by_label_full.items())
            },
            f"per_label_mAP@{top_k}": {
                label: float(np.mean(scores)) for label, scores in sorted(by_label_at_k.items())
            },
            "macro_species_mAP_full": float(
                np.mean([np.mean(scores) for scores in by_label_full.values()])
            )
            if by_label_full
            else 0.0,
            f"macro_species_mAP@{top_k}": float(
                np.mean([np.mean(scores) for scores in by_label_at_k.values()])
            )
            if by_label_at_k
            else 0.0,
            "per_species_summary_full": per_species_summary_full,
            f"per_species_summary@{top_k}": per_species_summary_at_k,
            "species_ranking_full_desc": [
                {
                    "label": label,
                    "mAP_full": float(summary["mean"]),
                    "count": int(summary["count"]),
                    "median": float(summary["median"]),
                    "std": float(summary["std"]),
                    "min": float(summary["min"]),
                    "max": float(summary["max"]),
                }
                for label, summary in sorted(
                    per_species_summary_full.items(),
                    key=lambda item: float(item[1]["mean"]),
                    reverse=True,
                )
            ],
            f"species_ranking@{top_k}_desc": [
                {
                    "label": label,
                    f"mAP@{top_k}": float(summary["mean"]),
                    "count": int(summary["count"]),
                    "median": float(summary["median"]),
                    "std": float(summary["std"]),
                    "min": float(summary["min"]),
                    "max": float(summary["max"]),
                }
                for label, summary in sorted(
                    per_species_summary_at_k.items(),
                    key=lambda item: float(item[1]["mean"]),
                    reverse=True,
                )
            ],
            "per_image_ap": per_image_ap,
            "num_queries": len(ap_full_scores),
        }

        if metrics["species_ranking_full_desc"]:
            metrics["best_species_mAP_full"] = metrics["species_ranking_full_desc"][0]
            metrics["worst_species_mAP_full"] = metrics["species_ranking_full_desc"][-1]
        if metrics[f"species_ranking@{top_k}_desc"]:
            metrics[f"best_species_mAP@{top_k}"] = metrics[f"species_ranking@{top_k}_desc"][0]
            metrics[f"worst_species_mAP@{top_k}"] = metrics[f"species_ranking@{top_k}_desc"][-1]

        if per_image_ap:
            sorted_full = sorted(per_image_ap, key=lambda item: item["ap_full"], reverse=True)
            sorted_at_k = sorted(per_image_ap, key=lambda item: item[f"ap@{top_k}"], reverse=True)
            metrics["best_image_ap_full"] = sorted_full[0]
            metrics["worst_image_ap_full"] = sorted_full[-1]
            metrics[f"best_image_ap@{top_k}"] = sorted_at_k[0]
            metrics[f"worst_image_ap@{top_k}"] = sorted_at_k[-1]

        return metrics
    finally:
        retriever.close()
