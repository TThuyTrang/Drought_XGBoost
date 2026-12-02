"""Trang 2 – Đánh giá mô hình (bảng metrics có Delta RMSE + lưới 2x2 biểu đồ, ADMIN & OFFICER)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui.charts import (
    build_feature_importance_chart,
    build_lag_correlation_chart,
    build_model_comparison_chart,
    build_residual_distribution_chart,
)
from app.ui.components import card_panel_header, empty_state, page_header, role_badge
from app.ui.data_cache import (
    get_feature_importances,
    get_forecasts,
    get_metrics,
    get_precip_soil_lag_correlations,
)
from app.ui.guards import require_page
from drought_prediction.data.display_helpers import enrich_metrics_with_delta_rmse
from drought_prediction.data.forecasts import (
    MODEL_LABELS,
    REGION_LABELS,
    available_models,
    build_metrics_dataframe,
    filter_forecasts,
)
from drought_prediction.data.provinces import STANDARD_PROVINCES


def _style_best_model_table(df: pd.DataFrame):
    if df.empty or "RMSE" not in df.columns or df["RMSE"].dropna().empty:
        return df
    best_idx = df["RMSE"].astype(float).idxmin()

    def _row_bg(row: pd.Series) -> list[str]:
        if row.name == best_idx:
            return ["background-color: #DCFCE7; font-weight: 700; color: #166534;"] * len(row)
        return [""] * len(row)

    return df.style.apply(_row_bg, axis=1)


def render_models_page() -> None:
    """Render Trang 2 – Đánh giá mô hình following layout spec (a–d)."""
    user = require_page("view_models")

    selectors: dict = {}

    def _render_header_actions() -> None:
        c_reg, c_prov = st.columns(2, gap="small")
        with c_reg:
            selectors["region"] = st.selectbox(
                "Nhóm tỉnh",
                options=list(REGION_LABELS.keys()),
                format_func=lambda r: REGION_LABELS.get(r, r),
                key="models_metrics_region",
            )
        with c_prov:
            selectors["province"] = st.selectbox(
                "Tỉnh so sánh",
                options=["Toàn ĐBSCL", *STANDARD_PROVINCES],
                key="models_compare_province",
            )

    # (a) page_header
    page_header(
        "Đánh giá mô hình",
        "Tập kiểm tra 2022–2025 (15,648 quan sát ô lưới × tháng)",
        actions=_render_header_actions,
        eyebrow="DroughtLens · Kiểm định & So sánh",
        badge_html=role_badge(str(user.get("role") or "")),
    )

    try:
        metrics_data = get_metrics()
    except FileNotFoundError as exc:
        st.error(f"Không tìm thấy tệp chỉ số đánh giá: {exc}")
        return

    selected_region = selectors["region"]
    province_opt = selectors["province"]

    # (b) Full-width metrics table with Delta RMSE & Recall %
    raw_metrics_df = build_metrics_dataframe(metrics_data, region=selected_region)
    metrics_df = enrich_metrics_with_delta_rmse(raw_metrics_df)

    with st.container(border=True):
        card_panel_header(
            "📊 Bảng chỉ số đánh giá mô hình",
            f"{REGION_LABELS.get(selected_region, selected_region)} · hàng tốt nhất tô xanh",
        )
        if metrics_df.empty:
            empty_state("Không có dữ liệu chỉ số đánh giá cho vùng đã chọn.", title="Chưa có metrics", icon="🤖")
        else:
            st.dataframe(
                _style_best_model_table(metrics_df),
                width="stretch",
                hide_index=True,
                column_config={
                    "R²": st.column_config.NumberColumn("R²", format="%.4f"),
                    "RMSE": st.column_config.NumberColumn("RMSE", format="%.4f"),
                    "MAE": st.column_config.NumberColumn("MAE", format="%.4f"),
                    "Bias": st.column_config.NumberColumn("Bias", format="%.4f"),
                    "Delta RMSE": st.column_config.NumberColumn(
                        "Delta RMSE",
                        help="Chênh lệch RMSE so với mô hình có RMSE thấp nhất",
                        format="+%.4f",
                    ),
                    "Recall hạn nặng": st.column_config.NumberColumn(
                        "Recall hạn nặng",
                        help="Tỉ lệ phát hiện đúng hạn nặng (SPEI-3 < -1.5)",
                        format="percent",
                    ),
                },
            )

    # (c) 2x2 Chart grid
    try:
        df = get_forecasts()
    except FileNotFoundError as exc:
        st.warning(f"Không tìm thấy dữ liệu dự báo để vẽ biểu đồ: {exc}")
        return

    models = available_models(df)
    if df.empty or not models:
        empty_state("Không có dữ liệu dự báo để vẽ biểu đồ so sánh.", title="Dữ liệu trống", icon="📈")
        return

    comp_df = (
        df
        if province_opt == "Toàn ĐBSCL"
        else filter_forecasts(df, provinces=[province_opt])
    )
    fi_df = get_feature_importances()
    lag_df = get_precip_soil_lag_correlations(province=province_opt)

    row1_l, row1_r = st.columns(2, gap="medium")
    with row1_l:
        with st.container(border=True):
            card_panel_header("1. Thực tế vs Dự báo", province_opt)
            selected_models = st.multiselect(
                "Mô hình hiển thị",
                options=models,
                default=models[:4],
                format_func=lambda m: MODEL_LABELS.get(m, m),
                key="models_compare_list",
            )
            if not selected_models:
                empty_state("Chọn ít nhất 1 mô hình để vẽ biểu đồ.", title="Chưa chọn mô hình")
            elif comp_df.empty:
                empty_state(f"Không có dữ liệu dự báo cho '{province_opt}'.", title="Không có dữ liệu")
            else:
                st.plotly_chart(
                    build_model_comparison_chart(comp_df, selected_models, scope_label=province_opt),
                    width="stretch",
                )

    with row1_r:
        with st.container(border=True):
            card_panel_header("2. Phân phối phần dư", f"Weighted Ensemble · {province_opt}")
            if comp_df.empty:
                empty_state("Không có dữ liệu phần dư.", title="Không có dữ liệu")
            else:
                st.plotly_chart(
                    build_residual_distribution_chart(
                        comp_df,
                        model_col="weighted_ensemble",
                        scope_label=province_opt,
                    ),
                    width="stretch",
                )

    row2_l, row2_r = st.columns(2, gap="medium")
    with row2_l:
        with st.container(border=True):
            card_panel_header("3. Độ quan trọng đặc trưng", "XGBoost & Random Forest")
            if fi_df.empty:
                empty_state("Không trích xuất được độ quan trọng đặc trưng.", title="Thiếu tệp mô hình")
            else:
                st.plotly_chart(build_feature_importance_chart(fi_df), width="stretch")

    with row2_r:
        with st.container(border=True):
            card_panel_header("4. Tương quan trễ 1–2 tháng", f"Thiếu hụt mưa vs Ẩm đất tầng rễ · {province_opt}")
            if lag_df.empty:
                empty_state("Không có dữ liệu tính tương quan trễ.", title="Thiếu dữ liệu đặc trưng")
            else:
                st.plotly_chart(build_lag_correlation_chart(lag_df, scope_label=province_opt), width="stretch")

    # (d) Small footer note
    weighted_cfg = metrics_data.get("weighted_ensemble", {})
    half_width = weighted_cfg.get("prediction_interval", {}).get("half_width")
    hw_txt = f" (bán kính ±{float(half_width):.3f})" if half_width is not None else ""
    st.caption(
        f"ℹ️ Lưu ý: Khoảng 95%{hw_txt} là xấp xỉ chuẩn dựa trên sai số kiểm định 2019–2021, "
        "chưa hiệu chuẩn thực nghiệm (conformal calibration)."
    )


render_models_page()
