from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


def connect_database(database_path: Path) -> sqlite3.Connection:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    return connection


def create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        DROP TABLE IF EXISTS query_logs;
        DROP TABLE IF EXISTS features;
        DROP TABLE IF EXISTS images;

        CREATE TABLE images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            label TEXT NOT NULL,
            raw_path TEXT NOT NULL,
            clean_path TEXT NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            format TEXT NOT NULL,
            curated_ok INTEGER NOT NULL,
            notes TEXT
        );

        CREATE TABLE features (
            image_id INTEGER PRIMARY KEY,
            hsv_global TEXT NOT NULL,
            hsv_layout TEXT NOT NULL,
            lbp_hist TEXT NOT NULL,
            glcm_vec TEXT NOT NULL,
            shape_vec TEXT NOT NULL,
            mask_path TEXT NOT NULL,
            extracted_at TEXT NOT NULL,
            FOREIGN KEY (image_id) REFERENCES images(id)
        );

        CREATE TABLE query_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            query_path TEXT NOT NULL,
            top5_ids TEXT NOT NULL,
            component_scores_json TEXT NOT NULL,
            total_scores_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    connection.commit()


def insert_image(connection: sqlite3.Connection, payload: dict[str, Any]) -> int:
    cursor = connection.execute(
        """
        INSERT INTO images(label, raw_path, clean_path, width, height, format, curated_ok, notes)
        VALUES (:label, :raw_path, :clean_path, :width, :height, :format, :curated_ok, :notes)
        """,
        payload,
    )
    return int(cursor.lastrowid)


def insert_features(connection: sqlite3.Connection, payload: dict[str, Any]) -> None:
    serialized = {
        "image_id": payload["image_id"],
        "hsv_global": json.dumps(payload["hsv_global"]),
        "hsv_layout": json.dumps(payload["hsv_layout"]),
        "lbp_hist": json.dumps(payload["lbp_hist"]),
        "glcm_vec": json.dumps(payload["glcm_vec"]),
        "shape_vec": json.dumps(payload["shape_vec"]),
        "mask_path": payload["mask_path"],
        "extracted_at": payload["extracted_at"],
    }
    connection.execute(
        """
        INSERT INTO features(image_id, hsv_global, hsv_layout, lbp_hist, glcm_vec, shape_vec, mask_path, extracted_at)
        VALUES (:image_id, :hsv_global, :hsv_layout, :lbp_hist, :glcm_vec, :shape_vec, :mask_path, :extracted_at)
        """,
        serialized,
    )


def load_index_dataframe(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT
            images.id,
            images.label,
            images.raw_path,
            images.clean_path,
            images.notes,
            features.mask_path,
            features.hsv_global,
            features.hsv_layout,
            features.lbp_hist,
            features.glcm_vec,
            features.shape_vec
        FROM images
        JOIN features ON images.id = features.image_id
        WHERE images.curated_ok = 1
        ORDER BY images.id
        """
    ).fetchall()
    output: list[dict[str, Any]] = []
    for row in rows:
        output.append(
            {
                "id": row["id"],
                "label": row["label"],
                "raw_path": row["raw_path"],
                "clean_path": row["clean_path"],
                "notes": row["notes"],
                "mask_path": row["mask_path"],
                "hsv_global": json.loads(row["hsv_global"]),
                "hsv_layout": json.loads(row["hsv_layout"]),
                "lbp_hist": json.loads(row["lbp_hist"]),
                "glcm_vec": json.loads(row["glcm_vec"]),
                "shape_vec": json.loads(row["shape_vec"]),
            }
        )
    return output


def insert_query_log(
    connection: sqlite3.Connection,
    *,
    query_path: str,
    top5_ids: list[int],
    component_scores: list[dict[str, Any]],
    total_scores: list[dict[str, Any]],
    created_at: str,
) -> int:
    cursor = connection.execute(
        """
        INSERT INTO query_logs(query_path, top5_ids, component_scores_json, total_scores_json, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            query_path,
            json.dumps(top5_ids),
            json.dumps(component_scores, ensure_ascii=False),
            json.dumps(total_scores, ensure_ascii=False),
            created_at,
        ),
    )
    return int(cursor.lastrowid)
