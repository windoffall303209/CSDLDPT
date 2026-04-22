from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import CBIRConfig
from .database import connect_database, create_schema, insert_features, insert_image
from .features import extract_feature_bundle
from .preprocessing import iter_image_paths, preprocess_image


def _clear_directory(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for path in directory.iterdir():
        if path.is_file():
            path.unlink()


def build_index(config: CBIRConfig | None = None) -> dict[str, Any]:
    config = config or CBIRConfig()
    config.ensure_directories()
    _clear_directory(config.clean_dir)
    _clear_directory(config.mask_dir)

    connection = connect_database(config.database_path)
    create_schema(connection)

    records: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    indexed_count = 0

    for idx, image_path in enumerate(iter_image_paths(config.dataset_dir), start=1):
        result = preprocess_image(image_path, config=config, image_index=idx)
        image_payload = {
            "label": result.label,
            "raw_path": result.raw_path,
            "clean_path": result.clean_path,
            "width": result.width,
            "height": result.height,
            "format": result.format,
            "curated_ok": int(result.curated_ok),
            "notes": result.notes,
        }
        image_id = insert_image(connection, image_payload)
        record = {
            "id": image_id,
            **result.to_metadata(),
        }
        records.append(record)

        if result.curated_ok:
            features = extract_feature_bundle(result.standardized_rgb, result.mask, config=config)
            insert_features(
                connection,
                {
                    "image_id": image_id,
                    **features.as_serializable(),
                    "mask_path": result.mask_path,
                    "extracted_at": datetime.now().isoformat(timespec="seconds"),
                },
            )
            indexed_count += 1
        else:
            review_rows.append(record)

    connection.commit()
    connection.close()

    label_counter = Counter(record["label"] for record in records if record["curated_ok"])
    rejected_counter = Counter(record["label"] for record in records if not record["curated_ok"])

    report = {
        "dataset_dir": str(config.dataset_dir.as_posix()),
        "total_images": len(records),
        "indexed_images": indexed_count,
        "rejected_images": len(records) - indexed_count,
        "indexed_by_label": dict(sorted(label_counter.items())),
        "rejected_by_label": dict(sorted(rejected_counter.items())),
        "database_path": str(config.database_path.as_posix()),
        "clean_dir": str(config.clean_dir.as_posix()),
        "mask_dir": str(config.mask_dir.as_posix()),
    }

    config.report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    fieldnames = [
        "id",
        "label",
        "raw_path",
        "clean_path",
        "mask_path",
        "width",
        "height",
        "format",
        "curated_ok",
        "notes",
        "blur_variance",
        "mask_area_ratio",
        "bbox_area_ratio",
        "border_touch_ratio",
        "num_components",
        "foreground_pixels",
    ]

    with config.curated_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    with config.review_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(review_rows)

    return report
