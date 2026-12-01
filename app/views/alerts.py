"""Alert workflow management view (requires view_alerts permission)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from app.ui.data_cache import get_forecasts
from app.ui.guards import require_page
from drought_prediction.analytics.drought_classifier import classify_spei3
from drought_prediction.auth.permissions import PermissionDenied, can
from drought_prediction.data.forecasts import (
    MODEL_LABELS,
    latest_forecast_month,
    latest_province_spei,
    province_month_spei,
)
from drought_prediction.data.provinces import STANDARD_PROVINCES
from drought_prediction.services.alerts import (
    ALERT_STATUSES,
    STATUS_LABELS,
    AlertNotFoundError,
    DuplicateActiveAlertError,
    InvalidAlertTransitionError,
    advance_alert,
    create_alert,
    list_alerts,
)

_FORM_MODELS: tuple[str, ...] = (
    "weighted_ensemble",
    "xgboost",
    "lstm",
    "random_forest",
)

_LATEST_PRESET_KEY = "__LATEST__"

# Plain-language drought level presets for months outside 2022–2025 forecast data
_SEVERITY_PRESETS: tuple[tuple[str, float, str], ...] = (
    ("Bình thường", 0.0, "🟢 Bình thường (SPEI-3 > -0.5) — Không có dấu hiệu thiếu nước"),
    ("Hạn nhẹ", -0.75, "🟡 Hạn nhẹ (-1.0 đến -0.5) — Bắt đầu thiếu ẩm, theo dõi độ mặn"),
    ("Hạn vừa", -1.25, "🟠 Hạn vừa (-1.5 đến -1.0) — Thiếu nước rõ rệt, cần điều tiết tưới"),
    ("Hạn nặng đến cực đoan", -1.75, "🔴 Hạn nặng đến cực đoan (< -1.5) — Khẩn cấp hạn mặn"),
)
_PRESET_SPEI_MAP: dict[str, float] = {k: v for k, v, _ in _SEVERITY_PRESETS}
_PRESET_LABEL_MAP: dict[str, str] = {k: lbl for k, _, lbl in _SEVERITY_PRESETS}


def _month_calendar_bounds(forecasts_df: pd.DataFrame) -> tuple[date, date, date]:
    """Return ``(min_date, max_date, default_date)`` for the locked calendar picker."""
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

    min_date = date(first_y, first_m, 1)
    max_date = date(last_y + 2, 12, 31)
    default_date = date(last_y, last_m, 1)
    return min_date, max_date, default_date


def render_alerts_page() -> None:
    """Render the Cảnh báo page for creating and advancing drought alerts."""
    user = require_page("view_alerts")

    st.title("🚨 Quản lý Phiếu Cảnh báo Hạn hán")
    scope_text = (
        "Toàn bộ 13 tỉnh ĐBSCL"
        if user.get("role") == "ADMIN"
        else f"Tỉnh phụ trách: **{user.get('province')}**"
    )
    st.caption(f"Luồng xử lý: `NEW` → `IN_REVIEW` → `PUBLISHED` · Phạm vi: {scope_text}")

    try:
        forecasts_df = get_forecasts()
    except FileNotFoundError:
        forecasts_df = pd.DataFrame()
    min_date, max_date, default_date = _month_calendar_bounds(forecasts_df)
    default_month = latest_forecast_month(forecasts_df) or f"{default_date.year:04d}-{default_date.month:02d}"

    if can(user, "create_alert"):
        with st.expander("➕ Tạo phiếu cảnh báo thủ công", expanded=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                if user.get("role") == "OFFICER":
                    officer_prov = user.get("province") or ""
                    chosen_province = st.selectbox(
                        "Tỉnh áp dụng (khóa theo vai trò)",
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
                        f"Mặc định tháng mới nhất có dữ liệu ({default_month}); hệ thống tự lấy năm-tháng (YYYY-MM)."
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
                    f"📊 Đã có dữ liệu dự báo cho **{chosen_province}** tháng `{month_input.strip()}`: "
                    f"**{auto_sev}** (`SPEI-3 = {auto_spei:.2f}`). "
                    "Hệ thống sẽ tự động lấy chỉ số này khi lưu phiếu."
                )
                spei3_to_submit = auto_spei
            else:
                latest_info = (
                    latest_province_spei(
                        chosen_province,
                        model=model_input,
                        df=forecasts_df,
                    )
                    if not forecasts_df.empty
                    else None
                )
                preset_options: list[str] = []
                preset_labels = dict(_PRESET_LABEL_MAP)
                if latest_info is not None:
                    latest_ym, latest_val = latest_info
                    latest_sev, _ = classify_spei3(latest_val)
                    st.info(
                        f"🕒 Tháng `{month_input.strip()}` chưa có trong dữ liệu dự báo 2022–2025. "
                        f"Mặc định hệ thống tự lấy gợi ý từ **tháng mới nhất hiện có (`{latest_ym}`)** "
                        f"của **{chosen_province}**: **{latest_sev}** (`SPEI-3 = {latest_val:.2f}`)."
                    )
                    preset_options.append(_LATEST_PRESET_KEY)
                    preset_labels[_LATEST_PRESET_KEY] = (
                        f"🕒 Tự lấy theo dữ liệu mới nhất ({latest_ym}: {latest_sev}, SPEI-3 = {latest_val:.2f})"
                    )
                else:
                    st.warning(
                        f"Tháng `{month_input.strip()}` nằm ngoài dữ liệu dự báo 2022–2025. "
                        "Vui lòng chọn **mức độ hạn đánh giá** (không cần nhớ chỉ số SPEI-3):"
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
                    "Tôi có chỉ số SPEI-3 khí tượng cụ thể (tùy chọn nâng cao)",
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
            st.caption(
                "ℹ️ Chú giải thang SPEI-3: `> -0.5` Bình thường · `-1.0 đến -0.5` Hạn nhẹ · "
                "`-1.5 đến -1.0` Hạn vừa · `< -1.5` Hạn nặng đến cực đoan."
            )

            if st.button("Tạo phiếu cảnh báo", type="primary", key="alert_form_submit"):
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
                        f"Đã tạo phiếu #{created['id']} cho tỉnh {created['province']} "
                        f"tháng {created['month']} (SPEI-3: {created['spei3']:.2f} — {created['severity']})."
                    )
                    st.rerun()
                except (DuplicateActiveAlertError, PermissionDenied, ValueError) as exc:
                    st.error(str(exc))

    st.divider()
    st.subheader("Danh sách phiếu cảnh báo")

    status_filter = st.selectbox(
        "Lọc theo trạng thái",
        options=["Tất cả", *ALERT_STATUSES],
        format_func=lambda s: "Tất cả" if s == "Tất cả" else STATUS_LABELS.get(s, s),
        key="alerts_status_filter",
    )

    alerts = list_alerts(
        user,
        status=None if status_filter == "Tất cả" else status_filter,
    )

    if not alerts:
        st.info("Chưa có phiếu cảnh báo nào phù hợp với bộ lọc.")
        return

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

    actionable = [a for a in alerts if a["status"] in ("NEW", "IN_REVIEW")]
    if actionable:
        st.subheader("Xử lý chuyển trạng thái phiếu")
        for alert in actionable:
            if not can(user, "update_alert", province=alert["province"]):
                continue
            with st.container(border=True):
                left, right = st.columns([3, 1])
                with left:
                    st.markdown(
                        f"**Phiếu #{alert['id']} — {alert['province']} ({alert['month']})** · "
                        f"`{alert['status']}` · SPEI-3: `{alert['spei3']:.2f}` ({alert['severity']})"
                    )
                    if alert["note"]:
                        st.caption(f"Ghi chú: {alert['note']}")
                with right:
                    btn_label = (
                        "🔍 Chuyển sang Đang rà soát"
                        if alert["status"] == "NEW"
                        else "📢 Phát hành cảnh báo"
                    )
                    if st.button(btn_label, key=f"advance_alert_{alert['id']}"):
                        try:
                            updated = advance_alert(user, alert["id"])
                            st.success(
                                f"Đã chuyển phiếu #{updated['id']} sang `{updated['status']}`."
                            )
                            st.rerun()
                        except (
                            PermissionDenied,
                            InvalidAlertTransitionError,
                            AlertNotFoundError,
                        ) as exc:
                            st.error(str(exc))


render_alerts_page()
