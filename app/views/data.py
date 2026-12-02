"""Trang 3 – Dữ liệu dự báo chi tiết (header CTA Tải CSV + lọc Khu vực/Năm/Tháng/Mô hình)."""

from __future__ import annotations

import streamlit as st

from app.ui.components import card_panel_header, empty_state, page_header, role_badge
from app.ui.data_cache import get_forecasts
from app.ui.guards import require_page
from drought_prediction.auth.permissions import PermissionDenied, can
from drought_prediction.auth.service import record_csv_download
from drought_prediction.data.display_helpers import AREA_FILTER_PROVINCES
from drought_prediction.data.forecasts import MODEL_LABELS, available_models, filter_forecasts
from drought_prediction.data.provinces import STANDARD_PROVINCES


def _handle_csv_download_audit(
    user: dict,
    dataset_name: str,
    row_count: int,
    province: str | None,
) -> None:
    """Enforce download_data permission and write download_csv audit row."""
    record_csv_download(
        user,
        dataset_name=dataset_name,
        row_count=row_count,
        province=province,
    )


def render_data_page() -> None:
    """Render Trang 3 – Dữ liệu dự báo chi tiết following layout spec (a–c)."""
    user = require_page("view_data")

    download_slot_holder: dict = {}

    def _render_header_actions() -> None:
        download_slot_holder["slot"] = st.empty()

    # (a) page_header with right-side CTA placeholder filled after filters
    page_header(
        "Dữ liệu dự báo chi tiết",
        "Tra cứu dữ liệu điểm lưới đã chuẩn hóa (2022–2025) và xuất tệp CSV có kiểm toán",
        actions=_render_header_actions,
        eyebrow="DroughtLens · Kho Dữ liệu",
        badge_html=role_badge(str(user.get("role") or "")),
    )

    try:
        df = get_forecasts()
    except FileNotFoundError as exc:
        st.error(f"Không tìm thấy dữ liệu dự báo: {exc}")
        return

    if df.empty:
        empty_state("Tệp dữ liệu dự báo hiện rỗng.", title="Chưa có dữ liệu", icon="📂")
        return

    all_months = sorted(df["year_month"].dropna().unique().tolist())
    years = sorted({int(ym.split("-")[0]) for ym in all_months})
    models = available_models(df)

    # (b) Filter row: Khu vực, Năm, Tháng, Mô hình
    f1, f2, f3, f4 = st.columns([1.3, 0.9, 0.9, 1.3], gap="small")
    with f1:
        area_opt = st.selectbox(
            "Khu vực",
            options=list(AREA_FILTER_PROVINCES.keys()),
            key="data_area_group",
        )
    with f2:
        year_opt = st.selectbox(
            "Năm",
            options=["Tất cả", *years],
            key="data_year",
        )
    with f3:
        month_opt = st.selectbox(
            "Tháng",
            options=["Tất cả", *range(1, 13)],
            format_func=lambda m: "Tất cả" if m == "Tất cả" else f"Tháng {int(m):02d}",
            key="data_month",
        )
    with f4:
        model_opt = st.selectbox(
            "Mô hình",
            options=models,
            format_func=lambda m: MODEL_LABELS.get(m, m),
            key="data_model",
        )

    area_provinces = list(AREA_FILTER_PROVINCES[area_opt])
    with st.expander("Lọc nâng cao theo tỉnh cụ thể & khoảng tháng", expanded=False):
        a1, a2, a3 = st.columns([2, 1, 1])
        with a1:
            selected_provinces = st.multiselect(
                "Tỉnh cụ thể (mặc định theo Khu vực)",
                options=list(STANDARD_PROVINCES),
                default=area_provinces,
                key="data_provinces",
            )
        with a2:
            start_ym = st.selectbox("Từ tháng", options=all_months, index=0, key="data_start_ym")
        with a3:
            end_ym = st.selectbox(
                "Đến tháng",
                options=all_months,
                index=len(all_months) - 1,
                key="data_end_ym",
            )

    if start_ym > end_ym:
        st.warning(f"Khoảng thời gian không hợp lệ: {start_ym} > {end_ym}. Vui lòng chọn lại.")
        return

    # Intersect area group with explicit province selection
    effective_provinces = [p for p in selected_provinces if p in area_provinces] or area_provinces
    filtered_df = filter_forecasts(
        df,
        provinces=effective_provinces,
        start_ym=start_ym,
        end_ym=end_ym,
    )
    if year_opt != "Tất cả":
        filtered_df = filtered_df[filtered_df["year"] == int(year_opt)]
    if month_opt != "Tất cả":
        filtered_df = filtered_df[filtered_df["month"] == int(month_opt)]

    if filtered_df.empty:
        empty_state(
            "Không có bản ghi nào phù hợp với Khu vực, Năm, Tháng và Mô hình đã chọn.",
            title="Không tìm thấy dữ liệu",
            icon="🔎",
        )
        return

    # (c) Full-width fixed-height table with exact columns requested
    table_df = filtered_df[
        [
            c
            for c in ("year_month", "province", "lat_r", "lon_r", "actual_spei_3m", model_opt)
            if c in filtered_df.columns
        ]
    ].copy()
    table_df = table_df.rename(
        columns={
            "year_month": "Thời gian",
            "province": "Tỉnh",
            "lat_r": "Vĩ độ",
            "lon_r": "Kinh độ",
            "actual_spei_3m": "SPEI-3 thực tế",
            model_opt: "SPEI-3 dự báo",
        }
    )

    single_province = effective_provinces[0] if len(effective_provinces) == 1 else None
    file_name = f"spei3_{model_opt}_{start_ym}_to_{end_ym}.csv"

    # Populate header right-side CTA Download CSV button
    if can(user, "download_data", province=single_province):
        csv_bytes = table_df.to_csv(index=False).encode("utf-8-sig")
        try:
            download_slot_holder["slot"].download_button(
                label=f"⬇️ Tải CSV ({len(table_df):,} dòng)",
                data=csv_bytes,
                file_name=file_name,
                mime="text/csv",
                key="data_download_csv",
                width="stretch",
                on_click=_handle_csv_download_audit,
                kwargs={
                    "user": user,
                    "dataset_name": file_name,
                    "row_count": len(table_df),
                    "province": single_province,
                },
            )
        except PermissionDenied as exc:
            st.error(str(exc))

    with st.container(border=True):
        card_panel_header(
            "📋 Bảng dữ liệu dự báo chi tiết",
            f"{len(table_df):,} dòng · {table_df['Tỉnh'].nunique()} tỉnh · {MODEL_LABELS.get(model_opt, model_opt)}",
        )
        st.dataframe(
            table_df,
            width="stretch",
            hide_index=True,
            height=460,
            column_config={
                "Vĩ độ": st.column_config.NumberColumn("Vĩ độ", format="%.2f"),
                "Kinh độ": st.column_config.NumberColumn("Kinh độ", format="%.2f"),
                "SPEI-3 thực tế": st.column_config.NumberColumn("SPEI-3 thực tế", format="%.3f"),
                "SPEI-3 dự báo": st.column_config.NumberColumn("SPEI-3 dự báo", format="%.3f"),
            },
        )


render_data_page()
