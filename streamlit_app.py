from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import streamlit as st
import streamlit.runtime as st_runtime
from PIL import Image

from cbir_system import CBIRConfig, CBIRRetriever, evaluate_map


def _running_in_streamlit() -> bool:
    return st_runtime.exists()


if __name__ == "__main__" and not _running_in_streamlit():
    print("Run this app with: streamlit run streamlit_app.py")
    raise SystemExit(0)


def _format_metadata_frame(metadata: dict) -> pd.DataFrame:
    rows = []
    for key, value in metadata.items():
        if isinstance(value, float):
            display_value = f"{value:.4f}"
        else:
            display_value = str(value)
        rows.append({"field": key, "value": display_value})
    return pd.DataFrame(rows)


st.set_page_config(page_title="CBIR Động Vật Bốn Chân", layout="wide")

config = CBIRConfig()

st.title("CBIR Động Vật Bốn Chân Không Dùng Học Sâu")
st.caption("rembg + đặc trưng màu/texture/shape thủ công + SQLite")

if not config.database_path.exists():
    st.error("Chưa có cơ sở dữ liệu chỉ mục. Hãy chạy `python scripts/build_index.py` trước.")
    st.stop()

retriever = CBIRRetriever(config=config)

with st.sidebar:
    st.header("Nguồn ảnh truy vấn")
    upload = st.file_uploader("Tải ảnh mới", type=["jpg", "jpeg", "png", "webp", "avif"])
    dataset_mode = st.checkbox("Hoặc chọn ảnh ngay trong dataset", value=upload is None)
    selected_path = None
    if dataset_mode:
        labels = sorted({row["label"] for row in retriever.rows})
        selected_label = st.selectbox("Nhãn", labels)
        candidates = [row for row in retriever.rows if row["label"] == selected_label]
        selected = st.selectbox(
            "Ảnh mẫu",
            candidates,
            format_func=lambda row: Path(row["raw_path"]).name,
        )
        selected_path = Path(selected["raw_path"])

tab_query, tab_metrics = st.tabs(["Demo truy vấn", "Đánh giá"])

with tab_query:
    query_path = None
    temp_path = None
    if upload is not None:
        temp_file = NamedTemporaryFile(delete=False, suffix=Path(upload.name).suffix)
        temp_file.write(upload.getbuffer())
        temp_file.flush()
        temp_path = Path(temp_file.name)
        query_path = temp_path
    elif selected_path is not None:
        query_path = selected_path

    if query_path is not None:
        try:
            result = retriever.query_path(query_path)
        except ValueError as exc:
            st.error(str(exc))
        else:
            col_query, col_info = st.columns([1.2, 1.0])
            with col_query:
                st.subheader("Ảnh truy vấn")
                st.image(str(query_path), width="stretch")
            with col_info:
                st.subheader("Thông tin trung gian")
                st.dataframe(_format_metadata_frame(result.query_metadata), width="stretch")

            st.subheader("Top-5 ảnh giống nhất")
            cols = st.columns(5)
            for col, match in zip(cols, result.top_matches):
                with col:
                    st.image(match.clean_path, caption=f"{match.label}\nID={match.image_id}", width="stretch")
                    st.write(
                        {
                            "D": round(match.total_distance, 4),
                            "hsv_g": round(match.d_hsv_global, 4),
                            "hsv_l": round(match.d_hsv_layout, 4),
                            "tex": round(match.d_texture, 4),
                            "shape": round(match.d_shape, 4),
                        }
                    )

            st.subheader("Bảng điểm thành phần")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "image_id": int(match.image_id),
                            "label": str(match.label),
                            "raw_path": str(match.raw_path),
                            "total_distance": float(match.total_distance),
                            "d_hsv_global": float(match.d_hsv_global),
                            "d_hsv_layout": float(match.d_hsv_layout),
                            "d_texture": float(match.d_texture),
                            "d_shape": float(match.d_shape),
                        }
                        for match in result.top_matches
                    ]
                ),
                width="stretch",
            )
    else:
        st.info("Chọn một ảnh truy vấn để bắt đầu demo.")

with tab_metrics:
    if st.button("Tính mAP toàn bộ tập", type="primary"):
        metrics = evaluate_map(config=config, top_k=config.query_top_k)
        summary_frame = pd.DataFrame(
            [
                {"metric": "mAP_full_image_weighted", "value": float(metrics["mAP_full"])},
                {"metric": "mAP@5_image_weighted", "value": float(metrics["mAP@5"])},
                {"metric": "macro_species_mAP_full", "value": float(metrics["macro_species_mAP_full"])},
                {"metric": "macro_species_mAP@5", "value": float(metrics["macro_species_mAP@5"])},
                {"metric": "num_queries", "value": int(metrics["num_queries"])},
            ]
        )
        st.subheader("Tổng quan")
        st.dataframe(summary_frame, width="stretch")

        best_worst_frame = pd.DataFrame(
            [
                {
                    "view": "best_mAP_full",
                    "label": metrics["best_species_mAP_full"]["label"],
                    "score": float(metrics["best_species_mAP_full"]["mAP_full"]),
                },
                {
                    "view": "worst_mAP_full",
                    "label": metrics["worst_species_mAP_full"]["label"],
                    "score": float(metrics["worst_species_mAP_full"]["mAP_full"]),
                },
                {
                    "view": "best_mAP@5",
                    "label": metrics["best_species_mAP@5"]["label"],
                    "score": float(metrics["best_species_mAP@5"]["mAP@5"]),
                },
                {
                    "view": "worst_mAP@5",
                    "label": metrics["worst_species_mAP@5"]["label"],
                    "score": float(metrics["worst_species_mAP@5"]["mAP@5"]),
                },
            ]
        )
        st.subheader("Loài cao nhất và thấp nhất")
        st.dataframe(best_worst_frame, width="stretch")

        ranking_at5_frame = pd.DataFrame(metrics["species_ranking@5_desc"])
        ranking_full_frame = pd.DataFrame(metrics["species_ranking_full_desc"])
        merged_frame = ranking_at5_frame.merge(ranking_full_frame, on="label", how="left")
        st.subheader("Xếp hạng theo loài")
        st.dataframe(merged_frame, width="stretch")

        image_extremes_frame = pd.DataFrame(
            [
                {"view": "best_image_ap_full", **metrics["best_image_ap_full"]},
                {"view": "worst_image_ap_full", **metrics["worst_image_ap_full"]},
                {"view": "best_image_ap@5", **metrics["best_image_ap@5"]},
                {"view": "worst_image_ap@5", **metrics["worst_image_ap@5"]},
            ]
        )
        st.subheader("Ảnh tốt nhất và xấu nhất")
        st.dataframe(image_extremes_frame, width="stretch")

        per_image_frame = pd.DataFrame(metrics["per_image_ap"])
        st.subheader("AP của từng ảnh")
        selected_species = st.selectbox(
            "Xem chi tiết theo loài",
            sorted(per_image_frame["label"].unique().tolist()),
            key="species_ap_selector",
        )
        species_image_frame = (
            per_image_frame[per_image_frame["label"] == selected_species]
            .sort_values("ap@5")
            .reset_index(drop=True)
        )
        st.dataframe(species_image_frame, width="stretch")

retriever.close()
