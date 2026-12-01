"""Field reports submission, verification, and Field Accuracy view."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from app.ui.data_cache import get_forecasts
from app.ui.guards import require_page
from drought_prediction.auth.permissions import PermissionDenied, can
from drought_prediction.data.forecasts import latest_forecast_month
from drought_prediction.data.provinces import STANDARD_PROVINCES
from drought_prediction.services.field_reports import (
    CONDITION_DESCRIPTIONS,
    FIELD_CONDITIONS,
    MAX_NOTE_LENGTH,
    DuplicateFieldReportError,
    count_severe_field_reports,
    field_accuracy,
    field_accuracy_by_province,
    list_field_reports,
    submit_field_report,
)


def _calendar_bounds(forecasts_df: pd.DataFrame) -> tuple[date, date, date]:
    if not forecasts_df.empty and "year_month" in forecasts_df.columns:
        valid_months = sorted(forecasts_df["year_month"].dropna().astype(str).unique().tolist())
    else:
        valid_months = []

    if valid_months:
        first_y, first_m = (int(p) for p in valid_months[0].split("-"))
        last_y, last_m = (int(p) for p in valid_months[-1].split("-"))
    else:
        first_y, first_m = 2022, 1
        last_y, last_m = 2025, 12

    return date(first_y, first_m, 1), date(last_y + 2, 12, 31), date(last_y, last_m, 1)


def _format_accuracy(acc: float | None) -> str:
    return "Chưa đủ dữ liệu" if acc is None else f"{acc * 100:.1f}%"


def render_field_reports_page() -> None:
    """Render the Báo cáo thực địa page scoped by user role and province."""
    user = require_page("view_field_reports")
    role = user.get("role")
    user_province = user.get("province")

    st.title("📝 Báo cáo Thực địa & Đối chiếu Dự báo")
    if role == "ADMIN":
        scope_caption = "Phạm vi: **Toàn bộ 13 tỉnh ĐBSCL**"
    elif role == "OFFICER":
        scope_caption = f"Phạm vi tỉnh phụ trách: **{user_province}**"
    else:
        scope_caption = f"Tỉnh: **{user_province}** · Chỉ hiển thị báo cáo do bạn gửi"
    st.caption(scope_caption)

    try:
        forecasts_df = get_forecasts()
    except FileNotFoundError:
        forecasts_df = pd.DataFrame()
    min_date, max_date, default_date = _calendar_bounds(forecasts_df)
    default_ym = latest_forecast_month(forecasts_df) or f"{default_date.year:04d}-{default_date.month:02d}"

    # 1. Submission form
    if can(user, "submit_field_report"):
        with st.expander("➕ Gửi báo cáo hiện trạng thực địa", expanded=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                if role in ("OFFICER", "VIEWER"):
                    chosen_province = st.selectbox(
                        "Tỉnh (khóa theo tài khoản)",
                        options=[user_province or ""],
                        index=0,
                        disabled=True,
                        key="field_report_province",
                    )
                else:
                    chosen_province = st.selectbox(
                        "Tỉnh",
                        options=list(STANDARD_PROVINCES),
                        key="field_report_province",
                    )
            with c2:
                picked_date = st.date_input(
                    "Tháng báo cáo (khóa phạm vi)",
                    value=default_date,
                    min_value=min_date,
                    max_value=max_date,
                    format="YYYY-MM-DD",
                    help=(
                        f"Khóa trong phạm vi {min_date.strftime('%Y-%m')} → {max_date.strftime('%Y-%m')}. "
                        f"Mặc định tháng mới nhất có dự báo ({default_ym})."
                    ),
                    key="field_report_month",
                )
                eff_date = picked_date if isinstance(picked_date, date) else default_date
                report_month = f"{eff_date.year:04d}-{eff_date.month:02d}"
            with c3:
                chosen_condition = st.selectbox(
                    "Hiện trạng quan sát",
                    options=list(FIELD_CONDITIONS),
                    format_func=lambda c: CONDITION_DESCRIPTIONS.get(c, c),
                    key="field_report_condition",
                )

            note_input = st.text_area(
                f"Ghi chú hiện trường (tối đa {MAX_NOTE_LENGTH} ký tự)",
                value="",
                max_chars=MAX_NOTE_LENGTH,
                placeholder="Mô tả ngắn gọn tình hình nguồn nước, độ mặn, nứt nẻ đất tại địa phương...",
                key="field_report_note",
            )

            if st.button("Gửi báo cáo thực địa", type="primary", key="field_report_submit"):
                try:
                    created = submit_field_report(
                        user,
                        province=chosen_province,
                        month=report_month,
                        condition=chosen_condition,
                        note=note_input,
                    )
                    st.success(
                        f"Đã gửi báo cáo #{created['id']} cho **{created['province']}** "
                        f"tháng `{created['month']}` — Đối chiếu mô hình: **{created['match_label']}**."
                    )
                    st.rerun()
                except (DuplicateFieldReportError, PermissionDenied, ValueError) as exc:
                    st.error(str(exc))

    # 2. Field Accuracy & severe-report count (ADMIN & OFFICER only; hidden from VIEWER)
    if can(user, "view_field_accuracy"):
        st.divider()
        st.subheader("🎯 Đối chiếu Độ chính xác Thực địa (Field Accuracy)")

        overall_acc = field_accuracy(user)
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        acc_label = (
            "Field Accuracy (Toàn ĐBSCL)"
            if role == "ADMIN"
            else f"Field Accuracy ({user_province})"
        )
        col_m1.metric(acc_label, _format_accuracy(overall_acc["accuracy"]))
        col_m2.metric("Báo cáo đã đối chiếu", f"{overall_acc['evaluated_reports']:,}")
        col_m3.metric("Báo cáo khớp dự báo", f"{overall_acc['matched_reports']:,}")

        selected_stat_date = st.date_input(
            "Tháng thống kê báo cáo mức nặng (Thiếu nước tưới / Xâm nhập mặn nặng)",
            value=default_date,
            min_value=min_date,
            max_value=max_date,
            format="YYYY-MM-DD",
            key="field_severe_stat_month",
        )
        eff_stat_date = selected_stat_date if isinstance(selected_stat_date, date) else default_date
        stat_ym = f"{eff_stat_date.year:04d}-{eff_stat_date.month:02d}"
        severe_count = count_severe_field_reports(user, month=stat_ym)
        col_m4.metric(
            f"Thiếu nước / Mặn nặng ({stat_ym})",
            f"{severe_count:,}",
        )

        if role == "ADMIN":
            prov_rows = field_accuracy_by_province(user)
            if prov_rows:
                acc_df = pd.DataFrame(
                    [
                        {
                            "Tỉnh": r["province"],
                            "Tổng báo cáo": r["total_reports"],
                            "Đã đối chiếu": r["evaluated_reports"],
                            "Khớp dự báo": r["matched_reports"],
                            "Field Accuracy": _format_accuracy(r["accuracy"]),
                        }
                        for r in prov_rows
                    ]
                )
                st.dataframe(acc_df, width="stretch", hide_index=True)
            else:
                st.info("Chưa đủ dữ liệu báo cáo thực địa theo tỉnh để tổng hợp.")

    # 3. Reports table filtered strictly by role permissions
    st.divider()
    st.subheader("📋 Danh sách báo cáo thực địa")

    province_filter: str | None = None
    if role == "ADMIN":
        selected_prov_filter = st.selectbox(
            "Lọc theo tỉnh",
            options=["Tất cả", *STANDARD_PROVINCES],
            key="field_reports_province_filter",
        )
        province_filter = None if selected_prov_filter == "Tất cả" else selected_prov_filter

    reports = list_field_reports(user, province=province_filter)
    if not reports:
        st.info("Chưa có báo cáo thực địa nào trong phạm vi hiển thị.")
        return

    table_df = pd.DataFrame(
        [
            {
                "Mã": r["id"],
                "Người gửi": r["username"],
                "Tỉnh": r["province"],
                "Tháng": r["month"],
                "Hiện trạng": r["condition"],
                "SPEI-3 dự báo": (
                    round(r["predicted_spei3"], 3)
                    if r["predicted_spei3"] is not None
                    else None
                ),
                "Đối chiếu": r["match_label"],
                "Ghi chú": r["note"],
                "Thời gian gửi": r["created_at"],
            }
            for r in reports
        ]
    )
    st.dataframe(table_df, width="stretch", hide_index=True)


render_field_reports_page()
