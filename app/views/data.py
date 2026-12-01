"""Forecast dataset browser & authorized CSV export view (requires view_data)."""

from __future__ import annotations

import streamlit as st

from app.ui.data_cache import get_forecasts
from app.ui.guards import require_page
from drought_prediction.auth.permissions import PermissionDenied, can
from drought_prediction.auth.service import record_csv_download
from drought_prediction.data.forecasts import filter_forecasts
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
    """Render the Dữ liệu page with filters, preview table, and audited CSV export."""
    user = require_page("view_data")

    st.title("📂 Dữ liệu Dự báo SPEI-3 (2022–2025)")
    st.caption("Tra cứu bảng dữ liệu điểm lưới đã chuẩn hóa và xuất tệp CSV.")

    try:
        df = get_forecasts()
    except FileNotFoundError as exc:
        st.error(f"Không tìm thấy dữ liệu dự báo: {exc}")
        return

    if df.empty:
        st.warning("Tệp dữ liệu dự báo hiện rỗng.")
        return

    all_months = sorted(df["year_month"].dropna().unique().tolist())

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        selected_provinces = st.multiselect(
            "Lọc theo tỉnh (13 tỉnh chuẩn)",
            options=list(STANDARD_PROVINCES),
            default=list(STANDARD_PROVINCES),
            key="data_provinces",
        )
    with c2:
        start_ym = st.selectbox(
            "Từ tháng",
            options=all_months,
            index=0,
            key="data_start_ym",
        )
    with c3:
        end_ym = st.selectbox(
            "Đến tháng",
            options=all_months,
            index=len(all_months) - 1,
            key="data_end_ym",
        )

    if start_ym > end_ym:
        st.warning(
            f"Khoảng thời gian không hợp lệ: {start_ym} > {end_ym}. Vui lòng chọn lại."
        )
        return

    filtered_df = filter_forecasts(
        df,
        provinces=selected_provinces,
        start_ym=start_ym,
        end_ym=end_ym,
    )

    if filtered_df.empty:
        st.warning("Không có dữ liệu phù hợp với bộ lọc hiện tại.")
        return

    display_cols = [
        c
        for c in (
            "year_month",
            "province",
            "lat_r",
            "lon_r",
            "weighted_ensemble",
            "xgboost",
            "lstm",
            "random_forest",
            "seasonal_persistence",
            "actual_spei_3m",
            "severity",
        )
        if c in filtered_df.columns
    ]
    export_df = filtered_df[display_cols].copy()

    st.info(
        f"Hiển thị **{len(export_df):,}** dòng dữ liệu "
        f"({export_df['province'].nunique()} tỉnh, từ `{start_ym}` đến `{end_ym}`)."
    )
    st.dataframe(export_df, width="stretch", hide_index=True)

    single_province = selected_provinces[0] if len(selected_provinces) == 1 else None
    file_name = f"spei3_forecasts_{start_ym}_to_{end_ym}.csv"

    if can(user, "download_data", province=single_province):
        csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")
        try:
            st.download_button(
                label="⬇️ Tải xuống CSV",
                data=csv_bytes,
                file_name=file_name,
                mime="text/csv",
                key="data_download_csv",
                on_click=_handle_csv_download_audit,
                kwargs={
                    "user": user,
                    "dataset_name": file_name,
                    "row_count": len(export_df),
                    "province": single_province,
                },
            )
        except PermissionDenied as exc:
            st.error(str(exc))


render_data_page()
