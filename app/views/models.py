"""Model evaluation & comparison view (requires view_models permission)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui.charts import build_model_comparison_chart
from app.ui.data_cache import get_forecasts, get_metrics
from app.ui.guards import require_page
from drought_prediction.data.forecasts import (
    MODEL_LABELS,
    REGION_LABELS,
    available_models,
    build_metrics_dataframe,
    filter_forecasts,
)
from drought_prediction.data.provinces import STANDARD_PROVINCES


def render_models_page() -> None:
    """Render the Mô hình page showing upgraded metrics, ensemble weights, and comparisons."""
    require_page("view_models")

    st.title("🤖 Đánh giá & So sánh Mô hình Dự báo SPEI-3")
    st.caption(
        "Đánh giá dự báo trước 1 tháng trên giai đoạn kiểm thử 2022–2025 "
        "(15,648 quan sát ô lưới × tháng)."
    )

    try:
        metrics_data = get_metrics()
    except FileNotFoundError as exc:
        st.error(f"Không tìm thấy tệp chỉ số đánh giá: {exc}")
        return

    st.subheader("Bảng chỉ số đánh giá theo vùng")
    selected_region = st.selectbox(
        "Phạm vi đánh giá",
        options=list(REGION_LABELS.keys()),
        format_func=lambda r: REGION_LABELS.get(r, r),
        key="models_metrics_region",
    )

    metrics_df = build_metrics_dataframe(metrics_data, region=selected_region)
    if metrics_df.empty:
        st.warning("Không có dữ liệu chỉ số đánh giá cho vùng đã chọn.")
    else:
        st.dataframe(
            metrics_df,
            width="stretch",
            hide_index=True,
            column_config={
                "RMSE": st.column_config.NumberColumn("RMSE", format="%.4f"),
                "MAE": st.column_config.NumberColumn("MAE", format="%.4f"),
                "R²": st.column_config.NumberColumn("R²", format="%.4f"),
                "Bias": st.column_config.NumberColumn("Bias", format="%.4f"),
                "Recall hạn nặng": st.column_config.NumberColumn(
                    "Recall hạn nặng",
                    help="Tỉ lệ phát hiện đúng hạn nặng (SPEI-3 < -1.5)",
                    format="percent",
                ),
            },
        )

    weighted_cfg = metrics_data.get("weighted_ensemble", {})
    weights = weighted_cfg.get("weights", {})
    pi_cfg = weighted_cfg.get("prediction_interval", {})
    if weights:
        st.subheader("Trọng số Weighted Ensemble (nghịch đảo MSE kiểm định 2019–2021)")
        w_df = pd.DataFrame(
            [
                {"Mô hình thành phần": MODEL_LABELS.get(k, k), "Trọng số": float(v)}
                for k, v in weights.items()
            ]
        )
        c1, c2 = st.columns([2, 1])
        with c1:
            st.dataframe(
                w_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Trọng số": st.column_config.NumberColumn("Trọng số", format="percent"),
                },
            )
        with c2:
            half_width = pi_cfg.get("half_width")
            if half_width is not None:
                st.metric("Bán kính khoảng tin cậy 95%", f"±{float(half_width):.3f}")
            st.caption(
                "Khoảng tin cậy xấp xỉ từ hỗn hợp MSE kiểm định 2019–2021."
            )

    st.divider()
    st.subheader("So sánh chuỗi thời gian dự báo giữa các mô hình")
    try:
        df = get_forecasts()
    except FileNotFoundError as exc:
        st.warning(f"Không tìm thấy dữ liệu dự báo: {exc}")
        return

    models = available_models(df)
    if df.empty or not models:
        st.warning("Không có dữ liệu dự báo để so sánh.")
        return

    col_prov, col_mods = st.columns([1, 2])
    with col_prov:
        province_opt = st.selectbox(
            "Tỉnh so sánh",
            options=["Toàn ĐBSCL", *STANDARD_PROVINCES],
            key="models_compare_province",
        )
    with col_mods:
        selected_models = st.multiselect(
            "Các mô hình hiển thị",
            options=models,
            default=models[:4],
            format_func=lambda m: MODEL_LABELS.get(m, m),
            key="models_compare_list",
        )

    if not selected_models:
        st.warning("Vui lòng chọn ít nhất 1 mô hình để vẽ biểu đồ so sánh.")
        return

    comp_df = (
        df
        if province_opt == "Toàn ĐBSCL"
        else filter_forecasts(df, provinces=[province_opt])
    )
    if comp_df.empty:
        st.warning(f"Không có dữ liệu dự báo cho phạm vi '{province_opt}'.")
        return

    st.plotly_chart(
        build_model_comparison_chart(comp_df, selected_models, scope_label=province_opt),
        width="stretch",
    )


render_models_page()
