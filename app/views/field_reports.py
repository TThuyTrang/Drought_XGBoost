"""Trang 5 – Báo cáo thực địa (bố cục 40/60 cho ADMIN/OFFICER, toàn chiều rộng cho VIEWER)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from app.ui.components import (
    card_panel_header,
    condition_selector_tile,
    empty_state,
    page_header,
    role_badge,
)
from app.ui.data_cache import get_forecasts
from app.ui.guards import require_page
from app.ui.theme import SEVERITY_COLORS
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

_CONDITION_TILE_META: tuple[tuple[str, str, str], ...] = (
    ("Bình thường", "Đủ nước tưới, cây trồng ổn định", SEVERITY_COLORS["Bình thường"]),
    ("Nứt nẻ nhẹ", "Đất khô bề mặt, bắt đầu thiếu ẩm", SEVERITY_COLORS["Hạn nhẹ"]),
    ("Thiếu nước tưới", "Kênh mương cạn, thiếu nước rõ rệt", SEVERITY_COLORS["Hạn vừa"]),
    ("Xâm nhập mặn nặng", "Nước mặn sâu, không thể bơm tưới", SEVERITY_COLORS["Hạn nặng đến cực đoan"]),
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


def _format_match_result(report: dict) -> str:
    matched = report.get("matched")
    if matched is None:
        return "⚪ Chờ"
    return "🟢 Khớp" if int(matched) == 1 else "🔴 Lệch"


def _select_condition_callback(cond: str) -> None:
    st.session_state["field_report_condition"] = cond


def _render_submission_form(
    user: dict,
    min_date: date,
    max_date: date,
    default_date: date,
    default_ym: str,
) -> None:
    role = user.get("role")
    user_province = user.get("province")

    with st.container(border=True):
        card_panel_header("➕ Gửi báo cáo thực địa", "Mỗi tài khoản 1 báo cáo / tỉnh / tháng")

        if role in ("OFFICER", "VIEWER"):
            chosen_province = st.selectbox(
                "🔒 Tỉnh (khóa theo tài khoản)",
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

        picked_date = st.date_input(
            "Tháng báo cáo",
            value=default_date,
            min_value=min_date,
            max_value=max_date,
            format="YYYY-MM-DD",
            help=f"Khóa trong phạm vi {min_date.strftime('%Y-%m')} → {max_date.strftime('%Y-%m')}. Mặc định {default_ym}.",
            key="field_report_month",
        )
        eff_date = picked_date if isinstance(picked_date, date) else default_date
        report_month = f"{eff_date.year:04d}-{eff_date.month:02d}"

        # Sync 2x2 visual condition tiles with selectbox (keeps AppTest selectbox compatibility!)
        if "field_report_condition" not in st.session_state:
            st.session_state["field_report_condition"] = FIELD_CONDITIONS[0]
        active_cond = st.session_state["field_report_condition"]

        st.caption("Chọn tình trạng thực địa (4 mức):")
        row1 = st.columns(2, gap="small")
        row2 = st.columns(2, gap="small")
        tile_slots = [row1[0], row1[1], row2[0], row2[1]]
        for slot, (cond_key, cond_sub, cond_accent) in zip(tile_slots, _CONDITION_TILE_META):
            with slot:
                condition_selector_tile(
                    cond_key,
                    cond_sub,
                    cond_accent,
                    selected=(active_cond == cond_key),
                )
                st.button(
                    f"Chọn: {cond_key}",
                    key=f"field_cond_btn_{cond_key}",
                    on_click=_select_condition_callback,
                    args=(cond_key,),
                    width="stretch",
                )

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
            height=96,
            placeholder="Mô tả ngắn gọn nguồn nước, độ mặn, nứt nẻ đất...",
            key="field_report_note",
        )
        st.caption(f"Đã nhập: **{len(note_input)} / {MAX_NOTE_LENGTH}** ký tự")

        if st.button("📤 Gửi báo cáo", type="primary", key="field_report_submit", width="stretch"):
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
                    f"tháng `{created['month']}` — Đối chiếu: **{created['match_label']}**."
                )
                st.rerun()
            except (DuplicateFieldReportError, PermissionDenied, ValueError) as exc:
                st.error(str(exc))


def _render_reports_comparison_table(user: dict) -> None:
    role = user.get("role")
    with st.container(border=True):
        card_panel_header("📋 Đối chiếu thực địa và dự báo AI", "🟢 Khớp · 🔴 Lệch · ⚪ Chờ (chưa có dự báo)")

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
            empty_state(
                "Chưa có báo cáo thực địa nào trong phạm vi hiển thị.",
                title="Chưa có báo cáo",
                icon="📝",
            )
            return

        table_df = pd.DataFrame(
            [
                {
                    "Tháng": r["month"],
                    "Tỉnh": r["province"],
                    "Người gửi": r["username"],
                    "Tình trạng": r["condition"],
                    "SPEI-3 AI": (
                        round(r["predicted_spei3"], 3)
                        if r["predicted_spei3"] is not None
                        else None
                    ),
                    "Kết quả": _format_match_result(r),
                    "Ghi chú": r["note"],
                }
                for r in reports
            ]
        )
        st.dataframe(table_df, width="stretch", hide_index=True)


def render_field_reports_page() -> None:
    """Render Trang 5 – Báo cáo thực địa following layout spec (a–d)."""
    user = require_page("view_field_reports")
    role = user.get("role")
    user_province = user.get("province")

    scope_prefix = "Toàn ĐBSCL (13 tỉnh)" if role == "ADMIN" else f"Tỉnh {user_province}"
    page_header(
        "Báo cáo thực địa",
        f"{scope_prefix} · đối chiếu với dự báo Weighted Ensemble",
        eyebrow="DroughtLens · Quan trắc Thực địa",
        badge_html=role_badge(str(role or "")),
    )

    try:
        forecasts_df = get_forecasts()
    except FileNotFoundError:
        forecasts_df = pd.DataFrame()
    min_date, max_date, default_date = _calendar_bounds(forecasts_df)
    default_ym = latest_forecast_month(forecasts_df) or f"{default_date.year:04d}-{default_date.month:02d}"

    # (b) Row of metric cards — strictly hidden for VIEWER (L5: no empty space left!)
    if can(user, "view_field_accuracy"):
        overall_acc = field_accuracy(user)
        acc_label = (
            "Độ khớp thực tế (Toàn ĐBSCL)"
            if role == "ADMIN"
            else f"Độ khớp thực tế ({user_province})"
        )
        evaluated_n = int(overall_acc["evaluated_reports"])
        matched_n = int(overall_acc["matched_reports"])
        acc_delta = f"{matched_n} khớp / {evaluated_n} có dự báo"

        selected_stat_date = st.date_input(
            "Tháng thống kê báo cáo (báo cáo tháng & thiếu nước / mặn nặng)",
            value=default_date,
            min_value=min_date,
            max_value=max_date,
            format="YYYY-MM-DD",
            key="field_severe_stat_month",
        )
        eff_stat_date = selected_stat_date if isinstance(selected_stat_date, date) else default_date
        stat_ym = f"{eff_stat_date.year:04d}-{eff_stat_date.month:02d}"
        severe_count = count_severe_field_reports(user, month=stat_ym)
        all_scoped_reports = list_field_reports(user)
        month_reports_n = sum(1 for r in all_scoped_reports if str(r["month"]) == stat_ym)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(acc_label, _format_accuracy(overall_acc["accuracy"]), delta=acc_delta, delta_color="off")
        m2.metric(f"Báo cáo tháng ({stat_ym})", f"{month_reports_n:,}")
        m3.metric("Đã đối chiếu dự báo", f"{evaluated_n:,}")
        m4.metric(
            f"🔴 Thiếu nước / Mặn nặng ({stat_ym})",
            f"{severe_count:,}",
            delta="Cần chú ý" if severe_count > 0 else "Ổn định",
            delta_color="inverse" if severe_count > 0 else "off",
        )

        if role == "ADMIN":
            prov_rows = field_accuracy_by_province(user)
            if prov_rows:
                with st.expander("📊 Độ khớp thực tế theo từng tỉnh", expanded=True):
                    acc_df = pd.DataFrame(
                        [
                            {
                                "Tỉnh": r["province"],
                                "Tổng báo cáo": r["total_reports"],
                                "Có dự báo": r["evaluated_reports"],
                                "Khớp dự báo": r["matched_reports"],
                                "Độ khớp thực tế": _format_accuracy(r["accuracy"]),
                            }
                            for r in prov_rows
                        ]
                    )
                    st.dataframe(acc_df, width="stretch", hide_index=True)

    # (c) & (d) Layout: 40/60 for ADMIN & OFFICER; full-width form + own table for VIEWER
    if role == "VIEWER":
        if can(user, "submit_field_report"):
            _render_submission_form(user, min_date, max_date, default_date, default_ym)
        _render_reports_comparison_table(user)
    else:
        col_form, col_table = st.columns([40, 60], gap="medium")
        with col_form:
            if can(user, "submit_field_report"):
                _render_submission_form(user, min_date, max_date, default_date, default_ym)
        with col_table:
            _render_reports_comparison_table(user)


render_field_reports_page()
