"""Monitor dashboard view for Mekong Delta SPEI-3 drought forecasting."""

from __future__ import annotations

import streamlit as st

from app.ui.charts import (
    build_grid_map,
    build_province_bar_chart,
    build_severity_distribution_chart,
    build_timeseries_chart,
)
from app.ui.data_cache import get_forecasts, get_predictor_bundle
from app.ui.guards import require_page
from drought_prediction.analytics.drought_classifier import classify_spei3
from drought_prediction.auth.permissions import PermissionDenied, can
from drought_prediction.data.forecasts import (
    MODEL_LABELS,
    available_models,
    filter_forecasts,
    summarize_provinces,
)
from drought_prediction.data.provinces import STANDARD_PROVINCES
from drought_prediction.services.alerts import get_published_alerts
from drought_prediction.services.forecast_run import run_next_month


def _render_published_alerts_block(user: dict) -> None:
    """Render latest published alerts (3 recent months), independent of retro filters."""
    if not can(user, "view_published_alerts"):
        return

    st.subheader("🚨 Cảnh báo đã phát hành")
    published = get_published_alerts(user_province=user.get("province"))
    if not published:
        st.info("Hiện chưa có cảnh báo nào được phát hành")
        return

    for alert in published:
        is_mine = bool(alert.get("is_user_province"))
        badge = " ⭐ Tỉnh của bạn" if is_mine else ""
        published_date = str(alert.get("published_at") or alert.get("updated_at") or "")[:10]
        header = (
            f"**{alert['province']}{badge}** · Tháng `{alert['month']}` · "
            f"**{alert['severity']}** (SPEI-3: `{alert['spei3']:.2f}`) · "
            f"Ngày phát hành: `{published_date}`"
        )
        with st.container(border=True):
            if is_mine:
                st.warning(f"{header}\n\n{alert['recommendation']}")
            else:
                st.markdown(header)
                st.caption(alert["recommendation"])


def _render_next_month_forecast_block(user: dict) -> None:
    """Render t+1 forecast button and results when user has run_forecast permission."""
    if not can(user, "run_forecast"):
        return

    st.subheader("🚀 Dự báo tháng tới (t+1) & Tự sinh phiếu cảnh báo AI")
    col_btn, col_note = st.columns([1, 3])
    with col_btn:
        clicked = st.button(
            "Chạy dự báo tháng tới",
            type="primary",
            key="monitor_run_forecast_btn",
        )
    with col_note:
        scope_note = (
            "ADMIN: tự sinh phiếu `NEW` (AI) cho mọi tỉnh có SPEI-3 < -1.0."
            if user.get("role") == "ADMIN"
            else f"OFFICER: hiển thị bản đồ toàn vùng, chỉ tự sinh phiếu `NEW` (AI) cho tỉnh **{user.get('province')}** nếu SPEI-3 < -1.0."
        )
        st.caption(scope_note)

    if clicked:
        try:
            bundle = get_predictor_bundle()
            run_res = run_next_month(user, bundle=bundle)
            st.session_state["monitor_next_month_run"] = run_res
        except (PermissionDenied, FileNotFoundError, ValueError) as exc:
            st.error(str(exc))

    run_res = st.session_state.get("monitor_next_month_run")
    if not isinstance(run_res, dict):
        return

    target_m = run_res["target_month"]
    base_m = run_res["base_month"]
    created_n = len(run_res["created_alerts"])
    skipped_n = int(run_res["skipped_count"])
    drought_n = len(run_res["drought_provinces"])

    summary_msg = (
        f"Hoàn tất dự báo tháng **`{target_m}`** (từ dữ liệu nền `{base_m}`): "
        f"**{drought_n}** tỉnh có SPEI-3 < -1.0 · Tạo mới **{created_n}** phiếu cảnh báo AI"
    )
    if run_res.get("skip_message"):
        summary_msg += f" · {run_res['skip_message']}."
    else:
        summary_msg += "."
    st.success(summary_msg)

    c_m1, c_m2, c_m3 = st.columns(3)
    c_m1.metric("Tháng đích dự báo", target_m)
    c_m2.metric("Số tỉnh SPEI-3 < -1.0", f"{drought_n}")
    c_m3.metric("Phiếu AI mới tạo / Bỏ qua", f"{created_n} / {skipped_n}")

    top5_df = run_res["top5_df"]
    display_top5 = top5_df[["province", "spei3_ensemble", "severity", "recommendation"]].rename(
        columns={
            "province": "Tỉnh",
            "spei3_ensemble": "SPEI-3 dự báo (Ensemble)",
            "severity": "Mức độ hạn",
            "recommendation": "Khuyến nghị nông nghiệp",
        }
    )
    display_top5["SPEI-3 dự báo (Ensemble)"] = display_top5["SPEI-3 dự báo (Ensemble)"].round(3)

    st.markdown(f"**Top 5 tỉnh rủi ro hạn cao nhất tháng `{target_m}`**")
    st.dataframe(display_top5, width="stretch", hide_index=True)

    st.plotly_chart(
        build_grid_map(
            run_res["grid_df"],
            model_col="weighted_ensemble",
            title=f"Bản đồ điểm lưới dự báo SPEI-3 toàn vùng ĐBSCL — Tháng {target_m}",
        ),
        width="stretch",
    )


def render_monitor_page() -> None:
    """Render the Giám sát page with Tổng quan and Bản đồ tabs."""
    user = require_page("view_monitor")

    st.title("🌾 Giám sát & Dự báo Hạn hán SPEI-3 ĐBSCL")
    st.caption(
        "Dữ liệu dự báo giai đoạn 2022–2025 trên 13 tỉnh Đồng bằng sông Cửu Long "
        "(chỉ số SPEI-3 dự báo trước 1 tháng)."
    )

    _render_published_alerts_block(user)
    if can(user, "run_forecast"):
        st.divider()
        _render_next_month_forecast_block(user)
    st.divider()

    try:
        df = get_forecasts()
    except FileNotFoundError as exc:
        st.error(f"Không tìm thấy dữ liệu dự báo: {exc}")
        return

    if df.empty:
        st.warning("Tệp dữ liệu dự báo hiện không có bản ghi nào.")
        return

    models = available_models(df)
    if not models:
        st.warning("Không tìm thấy cột dự báo mô hình hợp lệ trong dữ liệu.")
        return

    all_months = sorted(df["year_month"].dropna().unique().tolist())
    if not all_months:
        st.warning("Dữ liệu không có thông tin tháng hợp lệ (YYYY-MM).")
        return

    with st.sidebar:
        st.header("Bộ lọc giám sát")
        selected_model = st.selectbox(
            "Mô hình dự báo",
            options=models,
            format_func=lambda m: MODEL_LABELS.get(m, m),
            key="monitor_model",
        )
        selected_provinces = st.multiselect(
            "Tỉnh / Thành phố (13 tỉnh ĐBSCL)",
            options=list(STANDARD_PROVINCES),
            default=list(STANDARD_PROVINCES),
            key="monitor_provinces",
        )
        start_ym = st.selectbox(
            "Từ tháng",
            options=all_months,
            index=0,
            key="monitor_start_ym",
        )
        end_ym = st.selectbox(
            "Đến tháng",
            options=all_months,
            index=len(all_months) - 1,
            key="monitor_end_ym",
        )

    if start_ym > end_ym:
        st.warning(
            f"Khoảng thời gian không hợp lệ: tháng bắt đầu ({start_ym}) "
            f"đang lớn hơn tháng kết thúc ({end_ym}). Vui lòng điều chỉnh bộ lọc."
        )
        return

    filtered_df = filter_forecasts(
        df,
        provinces=selected_provinces,
        start_ym=start_ym,
        end_ym=end_ym,
    )

    if filtered_df.empty:
        st.warning(
            "Không có dữ liệu phù hợp với bộ lọc hiện tại. "
            "Vui lòng chọn ít nhất 1 tỉnh và khoảng thời gian có dữ liệu."
        )
        return

    scope_label = (
        "Toàn ĐBSCL (13 tỉnh)"
        if len(selected_provinces) == len(STANDARD_PROVINCES)
        else f"{len(selected_provinces)} tỉnh đã chọn"
    )

    tab_overview, tab_map = st.tabs(["📊 Tổng quan", "🗺️ Bản đồ"])

    with tab_overview:
        valid_vals = filtered_df[selected_model].dropna()
        if valid_vals.empty:
            st.warning("Không có giá trị dự báo hợp lệ cho mô hình đã chọn.")
        else:
            avg_spei = float(valid_vals.mean())
            overall_severity, _ = classify_spei3(avg_spei)
            drought_rate = float((valid_vals <= -0.5).mean() * 100.0)
            summary_df = summarize_provinces(filtered_df, model=selected_model)
            driest_prov = summary_df.iloc[0]["Tỉnh"] if not summary_df.empty else "—"
            driest_val = (
                f"{summary_df.iloc[0]['SPEI-3 TB']:.2f}" if not summary_df.empty else "—"
            )

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("SPEI-3 trung bình", f"{avg_spei:.2f}")
            col2.metric("Mức độ chung", overall_severity)
            col3.metric("Tỉ lệ ô lưới hạn (≤ -0.5)", f"{drought_rate:.1f}%")
            col4.metric("Tỉnh khô hạn nhất", driest_prov, delta=f"SPEI-3: {driest_val}")

            st.plotly_chart(
                build_timeseries_chart(
                    filtered_df,
                    model_col=selected_model,
                    scope_label=scope_label,
                ),
                width="stretch",
            )

            c_left, c_right = st.columns(2)
            with c_left:
                st.plotly_chart(
                    build_severity_distribution_chart(filtered_df, model_col=selected_model),
                    width="stretch",
                )
            with c_right:
                st.plotly_chart(
                    build_province_bar_chart(summary_df),
                    width="stretch",
                )

            st.subheader("Bảng tổng hợp theo tỉnh")
            if summary_df.empty:
                st.warning("Không có dữ liệu tổng hợp tỉnh cho bộ lọc hiện tại.")
            else:
                st.dataframe(
                    summary_df.drop(columns=["Màu"]),
                    width="stretch",
                    hide_index=True,
                )

    with tab_map:
        filtered_months = sorted(filtered_df["year_month"].dropna().unique().tolist())
        if not filtered_months:
            st.warning("Không có tháng hợp lệ trong bộ lọc hiện tại để hiển thị bản đồ.")
            return

        selected_map_month = st.selectbox(
            "Chọn tháng hiển thị bản đồ (YYYY-MM)",
            options=filtered_months,
            index=len(filtered_months) - 1,
            key="monitor_map_month",
        )
        month_df = filter_forecasts(filtered_df, year_month=selected_map_month)
        if month_df.empty:
            st.warning(f"Không có dữ liệu điểm lưới cho tháng {selected_map_month}.")
            return

        st.plotly_chart(
            build_grid_map(
                month_df,
                model_col=selected_model,
                title=(
                    f"Bản đồ điểm lưới SPEI-3 tháng {selected_map_month} "
                    f"({MODEL_LABELS.get(selected_model, selected_model)})"
                ),
            ),
            width="stretch",
        )

        month_summary = summarize_provinces(month_df, model=selected_model)
        st.subheader(f"Chi tiết theo tỉnh tháng {selected_map_month}")
        if month_summary.empty:
            st.warning(f"Không có dữ liệu thống kê tỉnh cho tháng {selected_map_month}.")
        else:
            st.dataframe(
                month_summary.drop(columns=["Màu"]),
                width="stretch",
                hide_index=True,
            )


render_monitor_page()
