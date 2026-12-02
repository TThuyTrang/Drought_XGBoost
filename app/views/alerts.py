"""Trang 4 – Cảnh báo (bảng Kanban 3 cột / 3 tab điện thoại, ADMIN & OFFICER)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from app.ui.components import (
    empty_state,
    kanban_alert_card,
    kanban_column_header,
    page_header,
    role_badge,
)
from app.ui.data_cache import get_forecasts
from app.ui.guards import require_page
from drought_prediction.analytics.drought_classifier import classify_spei3
from drought_prediction.auth.permissions import PermissionDenied, can
from drought_prediction.data.display_helpers import (
    count_field_reports_by_province_month,
    group_alerts_by_status,
)
from drought_prediction.data.forecasts import (
    MODEL_LABELS,
    latest_forecast_month,
    latest_province_spei,
    province_month_spei,
)
from drought_prediction.data.provinces import STANDARD_PROVINCES
from drought_prediction.services.alerts import (
    AlertNotFoundError,
    DuplicateActiveAlertError,
    InvalidAlertTransitionError,
    advance_alert,
    create_alert,
    list_alerts,
)
from drought_prediction.services.field_reports import list_field_reports

_FORM_MODELS: tuple[str, ...] = (
    "weighted_ensemble",
    "xgboost",
    "lstm",
    "random_forest",
)

_LATEST_PRESET_KEY = "__LATEST__"

_SEVERITY_PRESETS: tuple[tuple[str, float, str], ...] = (
    ("Bình thường", 0.0, "🟢 Bình thường (SPEI-3 > -0.5) — Không có dấu hiệu thiếu nước"),
    ("Hạn nhẹ", -0.75, "🟡 Hạn nhẹ (-1.0 đến -0.5) — Bắt đầu thiếu ẩm, theo dõi độ mặn"),
    ("Hạn vừa", -1.25, "🟠 Hạn vừa (-1.5 đến -1.0) — Thiếu nước rõ rệt, cần điều tiết tưới"),
    ("Hạn nặng đến cực đoan", -1.75, "🔴 Hạn nặng đến cực đoan (< -1.5) — Khẩn cấp hạn mặn"),
)
_PRESET_SPEI_MAP: dict[str, float] = {k: v for k, v, _ in _SEVERITY_PRESETS}
_PRESET_LABEL_MAP: dict[str, str] = {k: lbl for k, _, lbl in _SEVERITY_PRESETS}


def _month_calendar_bounds(forecasts_df: pd.DataFrame) -> tuple[date, date, date]:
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


def _render_kanban_cards(
    user: dict,
    status_key: str,
    cards: list[dict],
    fr_counts: dict[tuple[str, str], int],
) -> None:
    """Render all alert cards belonging to a single Kanban status bucket."""
    if not cards:
        empty_labels = {
            "NEW": "Không có phiếu mới chờ tiếp nhận.",
            "IN_REVIEW": "Không có phiếu nào đang xử lý.",
            "PUBLISHED": "Chưa có phiếu nào được phát hành.",
        }
        empty_state(
            empty_labels.get(status_key, "Chưa có phiếu."),
            title="Cột trống",
            icon="📋",
        )
        return

    for alert in cards:
        rep_cnt = fr_counts.get((str(alert["province"]), str(alert["month"])), 0)
        kanban_alert_card(alert, field_report_count=rep_cnt)

        # At most ONE transition button per card, strictly shown only if permitted
        if status_key in ("NEW", "IN_REVIEW") and can(user, "update_alert", province=alert["province"]):
            btn_label = "Tiếp nhận" if status_key == "NEW" else "Phát hành cảnh báo"
            btn_type = "secondary" if status_key == "NEW" else "primary"
            if st.button(
                btn_label,
                type=btn_type,
                key=f"advance_alert_{alert['id']}",
                width="stretch",
            ):
                try:
                    updated = advance_alert(user, alert["id"])
                    st.success(f"Đã chuyển phiếu #{updated['id']} sang `{updated['status']}`.")
                    st.rerun()
                except (PermissionDenied, InvalidAlertTransitionError, AlertNotFoundError) as exc:
                    st.error(str(exc))


def render_alerts_page() -> None:
    """Render Trang 4 – Cảnh báo in a 3-column Kanban board (with 3-tab mobile mode)."""
    user = require_page("view_alerts")
    is_admin = user.get("role") == "ADMIN"

    try:
        forecasts_df = get_forecasts()
    except FileNotFoundError:
        forecasts_df = pd.DataFrame()
    min_date, max_date, default_date = _month_calendar_bounds(forecasts_df)
    default_month = latest_forecast_month(forecasts_df) or f"{default_date.year:04d}-{default_date.month:02d}"

    # Live DB reads (R8: never cached)
    all_visible_alerts = list_alerts(user)
    active_count = sum(1 for a in all_visible_alerts if a["status"] in ("NEW", "IN_REVIEW"))
    avail_months = sorted({str(a["month"]) for a in all_visible_alerts}, reverse=True)

    scope_label = "13 tỉnh" if is_admin else f"Tỉnh {user.get('province')}"
    filter_state: dict = {}

    def _render_header_actions() -> None:
        if is_admin:
            c_m, c_p = st.columns(2, gap="small")
        else:
            c_m = st.container()
            c_p = None

        with c_m:
            filter_state["month"] = st.selectbox(
                "Tháng",
                options=["Tất cả", *avail_months],
                key="alerts_month_filter",
            )
        if c_p is not None:
            with c_p:
                filter_state["province"] = st.selectbox(
                    "Tỉnh",
                    options=["Tất cả", *STANDARD_PROVINCES],
                    key="alerts_province_filter",
                )
        else:
            filter_state["province"] = "Tất cả"

    # (a) page_header
    page_header(
        "Cảnh báo",
        f"{scope_label} · {active_count} phiếu đang theo dõi",
        actions=_render_header_actions,
        eyebrow="DroughtLens · Bảng Kanban Cảnh báo",
        badge_html=role_badge(str(user.get("role") or "")),
    )

    # Create manual alert form inside collapsible expander (kept accessible for officers/admin)
    if can(user, "create_alert"):
        with st.expander("➕ Tạo phiếu thủ công", expanded=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                if user.get("role") == "OFFICER":
                    officer_prov = user.get("province") or ""
                    chosen_province = st.selectbox(
                        "🔒 Tỉnh áp dụng (khóa theo vai trò)",
                        options=[officer_prov],
                        index=0,
                        disabled=True,
                        key="alert_form_province",
                    )
                else:
                    chosen_province = st.selectbox(
                        "Tỉnh áp dụng",
                        options=list(STANDARD_PROVINCES),
                        key="alert_form_province",
                    )
            with c2:
                picked_date = st.date_input(
                    "Chọn tháng trên lịch (khóa phạm vi)",
                    value=default_date,
                    min_value=min_date,
                    max_value=max_date,
                    format="YYYY-MM-DD",
                    help=(
                        f"Khóa trong phạm vi {min_date.strftime('%Y-%m')} → {max_date.strftime('%Y-%m')}. "
                        f"Mặc định tháng mới nhất có dữ liệu ({default_month})."
                    ),
                    key="alert_form_month",
                )
                effective_date = picked_date if isinstance(picked_date, date) else default_date
                month_input = f"{effective_date.year:04d}-{effective_date.month:02d}"
            with c3:
                model_input = st.selectbox(
                    "Mô hình dự báo",
                    options=list(_FORM_MODELS),
                    format_func=lambda m: MODEL_LABELS.get(m, m),
                    key="alert_form_model",
                )

            try:
                auto_spei = (
                    province_month_spei(
                        chosen_province,
                        month_input,
                        model=model_input,
                        df=forecasts_df,
                    )
                    if not forecasts_df.empty
                    else None
                )
            except ValueError:
                auto_spei = None

            spei3_to_submit: float | None
            if auto_spei is not None:
                auto_sev, _ = classify_spei3(auto_spei)
                st.info(
                    f"📊 Dữ liệu dự báo **{chosen_province}** tháng `{month_input}`: "
                    f"**{auto_sev}** (`SPEI-3 = {auto_spei:.2f}`). Hệ thống tự lấy chỉ số này khi lưu."
                )
                spei3_to_submit = auto_spei
            else:
                latest_info = (
                    latest_province_spei(chosen_province, model=model_input, df=forecasts_df)
                    if not forecasts_df.empty
                    else None
                )
                preset_options: list[str] = []
                preset_labels = dict(_PRESET_LABEL_MAP)
                if latest_info is not None:
                    latest_ym, latest_val = latest_info
                    latest_sev, _ = classify_spei3(latest_val)
                    st.info(
                        f"🕒 Tháng `{month_input}` chưa có trong dữ liệu 2022–2025. "
                        f"Gợi ý từ tháng gần nhất (`{latest_ym}`): **{latest_sev}** (`SPEI-3 = {latest_val:.2f}`)."
                    )
                    preset_options.append(_LATEST_PRESET_KEY)
                    preset_labels[_LATEST_PRESET_KEY] = (
                        f"🕒 Tự lấy theo dữ liệu mới nhất ({latest_ym}: {latest_sev}, SPEI-3 = {latest_val:.2f})"
                    )
                preset_options.extend(k for k, _, _ in _SEVERITY_PRESETS)
                chosen_preset = st.selectbox(
                    "Nguồn mức độ hạn đánh giá",
                    options=preset_options,
                    index=0,
                    format_func=lambda k: preset_labels[k],
                    key="alert_form_severity_preset",
                )
                if chosen_preset == _LATEST_PRESET_KEY and latest_info is not None:
                    spei3_to_submit = latest_info[1]
                else:
                    spei3_to_submit = _PRESET_SPEI_MAP[chosen_preset]

                use_custom_spei = st.checkbox(
                    "Nhập chỉ số SPEI-3 cụ thể (tùy chọn nâng cao)",
                    value=False,
                    key="alert_form_custom_spei_toggle",
                )
                if use_custom_spei:
                    spei3_to_submit = st.number_input(
                        "Chỉ số SPEI-3 cụ thể",
                        min_value=-4.0,
                        max_value=4.0,
                        value=float(spei3_to_submit),
                        step=0.1,
                        key="alert_form_spei3",
                    )

            note_input = st.text_input(
                "Ghi chú nghiệp vụ",
                value="",
                placeholder="Ví dụ: Theo dõi mặn cửa sông, đề xuất đóng cống...",
                key="alert_form_note",
            )
            if st.button("➕ Tạo phiếu cảnh báo", type="primary", key="alert_form_submit"):
                try:
                    created = create_alert(
                        user,
                        province=chosen_province,
                        month=month_input,
                        spei3=spei3_to_submit,
                        model=model_input,
                        source="MANUAL",
                        note=note_input,
                    )
                    st.success(
                        f"Đã tạo phiếu #{created['id']} cho {created['province']} "
                        f"tháng {created['month']} (SPEI-3: {created['spei3']:.2f} — {created['severity']})."
                    )
                    st.rerun()
                except (DuplicateActiveAlertError, PermissionDenied, ValueError) as exc:
                    st.error(str(exc))

    # Apply header filters cleanly
    selected_prov = None if filter_state["province"] == "Tất cả" else filter_state["province"]
    alerts = list_alerts(user, province=selected_prov)
    if filter_state["month"] != "Tất cả":
        alerts = [a for a in alerts if str(a["month"]) == filter_state["month"]]

    if not alerts:
        empty_state(
            "Chưa có phiếu cảnh báo nào phù hợp với bộ lọc hiện tại.",
            title="Chưa có phiếu cảnh báo",
            icon="🚨",
        )
        return

    grouped = group_alerts_by_status(alerts)
    field_reports = list_field_reports(user) if can(user, "view_field_reports") else []
    fr_counts = count_field_reports_by_province_month(field_reports)

    # View mode selector: Desktop 3-column Kanban vs Mobile 3-tab view
    view_mode = st.radio(
        "Chế độ hiển thị",
        options=["Kanban (3 cột)", "Tab (Điện thoại)"],
        horizontal=True,
        label_visibility="collapsed",
        key="alerts_layout_mode",
    )

    if view_mode == "Tab (Điện thoại)":
        t_new, t_rev, t_pub = st.tabs(
            [
                f"🔴 Mới ({len(grouped['NEW'])})",
                f"🟡 Đang xử lý ({len(grouped['IN_REVIEW'])})",
                f"🟢 Đã cảnh báo ({len(grouped['PUBLISHED'])})",
            ]
        )
        with t_new:
            _render_kanban_cards(user, "NEW", grouped["NEW"], fr_counts)
        with t_rev:
            _render_kanban_cards(user, "IN_REVIEW", grouped["IN_REVIEW"], fr_counts)
        with t_pub:
            _render_kanban_cards(user, "PUBLISHED", grouped["PUBLISHED"], fr_counts)
    else:
        col_new, col_rev, col_pub = st.columns(3, gap="medium")
        with col_new:
            kanban_column_header("NEW", len(grouped["NEW"]))
            _render_kanban_cards(user, "NEW", grouped["NEW"], fr_counts)
        with col_rev:
            kanban_column_header("IN_REVIEW", len(grouped["IN_REVIEW"]))
            _render_kanban_cards(user, "IN_REVIEW", grouped["IN_REVIEW"], fr_counts)
        with col_pub:
            kanban_column_header("PUBLISHED", len(grouped["PUBLISHED"]))
            _render_kanban_cards(user, "PUBLISHED", grouped["PUBLISHED"], fr_counts)

    # Collapsible summary table (keeps full audit view & AppTest dataframe assertion)
    with st.expander(f"📑 Bảng tổng hợp ({len(alerts)} phiếu)", expanded=False):
        table_df = pd.DataFrame(
            [
                {
                    "Mã phiếu": a["id"],
                    "Tỉnh": a["province"],
                    "Tháng": a["month"],
                    "SPEI-3": round(a["spei3"], 3),
                    "Mức độ": a["severity"],
                    "Mô hình": MODEL_LABELS.get(a["model"], a["model"]),
                    "Trạng thái": a["status"],
                    "Nguồn": a["source"],
                    "Người tạo": a["created_by"],
                    "Cập nhật lúc": a["updated_at"],
                    "Ghi chú": a["note"],
                }
                for a in alerts
            ]
        )
        st.dataframe(table_df, width="stretch", hide_index=True)


render_alerts_page()
