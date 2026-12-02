"""Trang 1 – Giám sát hạn hán ĐBSCL (bố cục chuẩn a→e, không viết HTML rời trong view)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui.charts import (
    build_choropleth_map,
    build_grid_map,
    build_severity_distribution_chart,
    build_timeseries_chart,
)
from app.ui.components import (
    card_panel_header,
    empty_state,
    kpi_card,
    kpi_grid_4,
    page_header,
    published_alert_line_card,
    risk_province_row_card,
    role_badge,
    severity_legend_bar,
)
from app.ui.data_cache import (
    get_forecasts,
    get_lpa_deficit_table,
    get_mekong_geojson,
    get_predictor_bundle,
    get_southern_vietnam_context_geojson,
)
from app.ui.guards import require_page
from app.ui.theme import SEVERITY_COLORS, TOKENS, severity_color_for_spei
from drought_prediction.analytics.drought_classifier import classify_spei3
from drought_prediction.auth.permissions import PermissionDenied, can
from drought_prediction.data.boundaries import (
    build_choropleth_province_df,
    select_top5_risk_provinces,
)
from drought_prediction.data.forecasts import (
    MODEL_LABELS,
    available_models,
    filter_forecasts,
    summarize_provinces,
)
from drought_prediction.data.provinces import STANDARD_PROVINCES
from drought_prediction.services.alerts import get_published_alerts
from drought_prediction.services.forecast_run import run_next_month


def _format_mm_yyyy(ym: str) -> str:
    parts = str(ym).split("-")
    return f"{parts[1]}/{parts[0]}" if len(parts) == 2 else str(ym)


def _render_published_alerts_bar(user: dict) -> list[dict]:
    """Block (b): Prominent horizontal bar for published alerts, user province first."""
    if not can(user, "view_published_alerts"):
        return []

    published = get_published_alerts(user_province=user.get("province"))
    if not published:
        st.info("Hiện chưa có cảnh báo nào được phát hành")
        return []

    primary_alerts = published[:3]
    extra_alerts = published[3:]

    def _render_one(alert: dict) -> None:
        is_mine = bool(alert.get("is_user_province"))
        published_date = str(alert.get("published_at") or alert.get("updated_at") or "")[:10]
        if is_mine:
            line = (
                f"**{alert['province']} ⭐ Tỉnh của bạn** · **{alert['severity']}** · "
                f"Tháng `{alert['month']}` (SPEI-3: `{float(alert['spei3']):.2f}`)\n\n"
                f"{alert['recommendation']}"
            )
            st.warning(line)
        else:
            published_alert_line_card(
                province=str(alert["province"]),
                severity=str(alert["severity"]),
                month=str(alert["month"]),
                spei3=float(alert["spei3"]),
                recommendation=str(alert["recommendation"]),
                published_date=published_date,
                is_user_province=False,
            )

    with st.container(border=True):
        card_panel_header("🚨 Cảnh báo đã phát hành", f"{len(published)} phiếu hiệu lực")
        for alert in primary_alerts:
            _render_one(alert)
        if extra_alerts:
            with st.expander(f"Xem thêm ({len(extra_alerts)} phiếu)", expanded=False):
                for alert in extra_alerts:
                    _render_one(alert)

    return published


def _render_next_month_results(
    geojson: dict | None,
    context_geojson: dict | None,
) -> None:
    """Render t+1 forecast results when triggered from page_header button."""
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

    with st.container(border=True):
        card_panel_header(f"🚀 Kết quả dự báo t+1 (Tháng {_format_mm_yyyy(target_m)})", f"{created_n} phiếu AI mới · bỏ qua {skipped_n}")
        left_f, right_f = st.columns([62, 38], gap="medium")
        with left_f:
            if geojson:
                t1_prov_df = build_choropleth_province_df(
                    run_res["grid_df"],
                    model="weighted_ensemble",
                )
                st.plotly_chart(
                    build_choropleth_map(
                        t1_prov_df,
                        geojson,
                        context_geojson=context_geojson,
                        title="",
                        height=380,
                        show_colorbar=False,
                    ),
                    width="stretch",
                )
                severity_legend_bar()
            else:
                st.plotly_chart(
                    build_grid_map(
                        run_res["grid_df"],
                        model_col="weighted_ensemble",
                        title=f"Dự báo điểm lưới — Tháng {target_m}",
                        geojson=geojson,
                        context_geojson=context_geojson,
                    ),
                    width="stretch",
                )
        with right_f:
            top5_df = run_res["top5_df"]
            display_top5 = top5_df[["province", "spei3_ensemble", "severity", "recommendation"]].rename(
                columns={
                    "province": "Tỉnh",
                    "spei3_ensemble": "SPEI-3",
                    "severity": "Mức độ hạn",
                    "recommendation": "Khuyến nghị",
                }
            )
            display_top5["SPEI-3"] = display_top5["SPEI-3"].round(3)
            st.dataframe(display_top5, width="stretch", hide_index=True)


def render_monitor_page() -> None:
    """Render Trang 1 – Giám sát hạn hán ĐBSCL following layout spec (a–e)."""
    user = require_page("view_monitor")

    try:
        df = get_forecasts()
    except FileNotFoundError as exc:
        page_header("Giám sát hạn hán ĐBSCL", "Không thể tải dữ liệu dự báo")
        st.error(f"Không tìm thấy dữ liệu dự báo: {exc}")
        return

    if df.empty:
        page_header("Giám sát hạn hán ĐBSCL", "Dữ liệu dự báo hiện rỗng")
        empty_state("Tệp dữ liệu dự báo hiện không có bản ghi nào.", title="Dữ liệu rỗng")
        return

    models = available_models(df)
    all_months = sorted(df["year_month"].dropna().unique().tolist())
    if not models or not all_months:
        page_header("Giám sát hạn hán ĐBSCL", "Thiếu cột mô hình hoặc thông tin tháng hợp lệ")
        empty_state("Dữ liệu dự báo thiếu cột mô hình hoặc tháng YYYY-MM.", title="Dữ liệu chưa hợp lệ")
        return

    years = sorted({int(ym.split("-")[0]) for ym in all_months})
    latest_ym = all_months[-1]
    latest_year = int(latest_ym.split("-")[0])

    # Pre-resolve subtitle values from current session_state (fallback to latest)
    cur_model = st.session_state.get("monitor_model")
    if cur_model not in models:
        cur_model = models[0]
    cur_year = st.session_state.get("monitor_year")
    if cur_year not in years:
        cur_year = latest_year
    months_in_cur_year = sorted(
        {int(ym.split("-")[1]) for ym in all_months if ym.startswith(f"{cur_year:04d}-")}
    )
    cur_month_num = st.session_state.get("monitor_month_num")
    if cur_month_num not in months_in_cur_year:
        cur_month_num = months_in_cur_year[-1]
    preview_ym = f"{cur_year:04d}-{cur_month_num:02d}"

    can_forecast = can(user, "run_forecast")
    filter_holder: dict = {}

    def _render_header_actions() -> None:
        if can_forecast:
            col_filter, col_run = st.columns([1, 1.25], gap="small")
        else:
            col_filter = st.container()
            col_run = None

        with col_filter:
            with st.popover("🎛️ Lọc", width="stretch"):
                sel_year = st.selectbox(
                    "Năm",
                    options=years,
                    index=years.index(cur_year),
                    key="monitor_year",
                )
                avail_m = sorted(
                    {int(ym.split("-")[1]) for ym in all_months if ym.startswith(f"{sel_year:04d}-")}
                )
                default_m_idx = (
                    avail_m.index(cur_month_num) if cur_month_num in avail_m else len(avail_m) - 1
                )
                sel_month_num = st.selectbox(
                    "Tháng",
                    options=avail_m,
                    index=default_m_idx,
                    format_func=lambda m: f"Tháng {m:02d}",
                    key="monitor_month_num",
                )
                sel_model = st.selectbox(
                    "Mô hình",
                    options=models,
                    format_func=lambda m: MODEL_LABELS.get(m, m),
                    key="monitor_model",
                )
                with st.expander("Khoảng thời gian & 13 tỉnh", expanded=False):
                    r1, r2 = st.columns(2)
                    with r1:
                        start_ym = st.selectbox(
                            "Từ tháng",
                            options=all_months,
                            index=0,
                            key="monitor_start_ym",
                        )
                    with r2:
                        end_ym = st.selectbox(
                            "Đến tháng",
                            options=all_months,
                            index=len(all_months) - 1,
                            key="monitor_end_ym",
                        )
                    sel_provinces = st.multiselect(
                        "Tỉnh / Thành phố (13 tỉnh ĐBSCL)",
                        options=list(STANDARD_PROVINCES),
                        default=list(STANDARD_PROVINCES),
                        key="monitor_provinces",
                    )
                filter_holder.update(
                    {
                        "year": sel_year,
                        "month_num": sel_month_num,
                        "model": sel_model,
                        "start_ym": start_ym,
                        "end_ym": end_ym,
                        "provinces": sel_provinces,
                    }
                )

        if col_run is not None:
            with col_run:
                clicked = st.button(
                    "🚀 Chạy dự báo t+1",
                    type="primary",
                    key="monitor_run_forecast_btn",
                    width="stretch",
                )
                filter_holder["run_clicked"] = clicked

    # (a) page_header
    page_header(
        "Giám sát hạn hán ĐBSCL",
        f"Tháng {_format_mm_yyyy(preview_ym)} · {MODEL_LABELS.get(cur_model, cur_model)}",
        actions=_render_header_actions,
        eyebrow="DroughtLens · Trung tâm Giám sát",
        badge_html=role_badge(str(user.get("role") or "")),
    )

    try:
        geojson = get_mekong_geojson()
    except FileNotFoundError:
        geojson = None
    context_geojson = get_southern_vietnam_context_geojson()
    lpa_df = get_lpa_deficit_table()

    if filter_holder.get("run_clicked"):
        try:
            with st.spinner("Đang chạy 3 mô hình AI (XGBoost, Random Forest, LSTM) cho 326 ô lưới ĐBSCL..."):
                bundle = get_predictor_bundle()
                run_res = run_next_month(user, bundle=bundle)
                st.session_state["monitor_next_month_run"] = run_res
        except (PermissionDenied, FileNotFoundError, ValueError) as exc:
            st.error(str(exc))

    # (b) Thanh Cảnh báo đã phát hành
    published_alerts = _render_published_alerts_bar(user)

    # Optional t+1 result panel (appears immediately below alerts when executed)
    if can_forecast:
        _render_next_month_results(geojson, context_geojson)

    selected_model = filter_holder["model"]
    selected_provinces = filter_holder["provinces"]
    start_ym = filter_holder["start_ym"]
    end_ym = filter_holder["end_ym"]
    chosen_ym = f"{int(filter_holder['year']):04d}-{int(filter_holder['month_num']):02d}"

    if start_ym > end_ym:
        st.warning(
            f"Khoảng thời gian không hợp lệ: tháng bắt đầu ({start_ym}) "
            f"đang lớn hơn tháng kết thúc ({end_ym}). Vui lòng điều chỉnh trong nút Lọc."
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

    filtered_months = sorted(filtered_df["year_month"].dropna().unique().tolist())
    active_month = chosen_ym if chosen_ym in filtered_months else filtered_months[-1]
    month_df = filter_forecasts(filtered_df, year_month=active_month)
    choropleth_df = build_choropleth_province_df(
        month_df,
        model=selected_model,
        lpa_df=lpa_df,
        year_month=active_month,
    )
    top5_df = select_top5_risk_provinces(choropleth_df, limit=5)

    # (c) Hàng 4 thẻ KPI (4 cột desktop, 2x2 trên điện thoại)
    severe_count = int((choropleth_df["spei3"] < -1.5).sum()) if not choropleth_df.empty else 0
    if not choropleth_df.empty:
        min_row = choropleth_df.iloc[0]
        min_spei = float(min_row["spei3"])
        min_prov = str(min_row["province"])
        _, min_color = severity_color_for_spei(min_spei)
    else:
        min_spei, min_prov, min_color = None, "—", TOKENS["text_muted"]

    valid_lpa = (
        choropleth_df["lpa_deficit_pct"].dropna()
        if "lpa_deficit_pct" in choropleth_df.columns
        else pd.Series(dtype=float)
    )
    mean_lpa = float(valid_lpa.mean()) if not valid_lpa.empty else None
    lpa_color = (
        SEVERITY_COLORS["Hạn nặng đến cực đoan"]
        if mean_lpa is not None and mean_lpa <= -25
        else (
            SEVERITY_COLORS["Hạn vừa"]
            if mean_lpa is not None and mean_lpa < 0
            else SEVERITY_COLORS["Bình thường"]
        )
    )
    pub_count = len(published_alerts)

    kpi_grid_4(
        [
            kpi_card(
                "Tỉnh hạn nặng",
                severe_count,
                delta=f"Tháng {_format_mm_yyyy(active_month)} (SPEI-3 < -1.5)",
                color=SEVERITY_COLORS["Hạn nặng đến cực đoan"] if severe_count > 0 else SEVERITY_COLORS["Bình thường"],
                numeric_value=severe_count,
                decimals=0,
                suffix=" tỉnh",
                render=False,
            ),
            kpi_card(
                "SPEI-3 thấp nhất",
                "—" if min_spei is None else f"{min_spei:.2f}",
                delta=f"Khô hạn nhất: {min_prov}",
                color=min_color,
                numeric_value=min_spei,
                decimals=2,
                render=False,
            ),
            kpi_card(
                "Thiếu hụt mưa TB",
                "N/A" if mean_lpa is None else f"{mean_lpa:+.1f}%",
                delta=f"So với LPA tháng {_format_mm_yyyy(active_month)}",
                color=lpa_color,
                numeric_value=mean_lpa,
                decimals=1,
                suffix="%",
                sign=True,
                render=False,
            ),
            kpi_card(
                "Cảnh báo đã phát hành",
                pub_count,
                delta="Hiệu lực 3 tháng gần nhất",
                color=SEVERITY_COLORS["Hạn nặng đến cực đoan"] if pub_count > 0 else TOKENS["primary_blue"],
                numeric_value=pub_count,
                decimals=0,
                suffix=" phiếu",
                render=False,
            ),
        ]
    )

    # (d) Hàng chính 62/38: Bản đồ SPEI-3 13 tỉnh | Top 5 tỉnh rủi ro
    col_map, col_top5 = st.columns([62, 38], gap="medium")
    with col_map:
        with st.container(border=True):
            card_panel_header(
                "🗺️ Bản đồ SPEI-3 13 tỉnh",
                f"Tháng {_format_mm_yyyy(active_month)} · {MODEL_LABELS.get(selected_model, selected_model)}",
            )
            if geojson and not choropleth_df.empty:
                st.plotly_chart(
                    build_choropleth_map(
                        choropleth_df,
                        geojson,
                        context_geojson=context_geojson,
                        title="",
                        height=470,
                        show_colorbar=False,
                    ),
                    width="stretch",
                )
                severity_legend_bar()
            else:
                empty_state("Không có dữ liệu ranh giới tỉnh để hiển thị bản đồ.", title="Thiếu dữ liệu bản đồ")

    with col_top5:
        with st.container(border=True):
            card_panel_header("🔥 Top 5 tỉnh rủi ro", f"Tháng {_format_mm_yyyy(active_month)}")
            if top5_df.empty:
                empty_state("Không có dữ liệu xếp hạng tỉnh cho tháng đang chọn.", title="Chưa có dữ liệu")
            else:
                for row in top5_df.itertuples():
                    risk_province_row_card(
                        rank=int(row.rank),
                        province=str(row.province),
                        spei_val=float(row.spei3),
                        severity=str(row.severity),
                        short_recommendation=str(row.short_recommendation),
                        full_recommendation=str(row.recommendation),
                        lpa_label=str(row.lpa_label),
                    )
                    with st.expander(f"Khuyến nghị đầy đủ — {row.province}", expanded=False):
                        st.write(str(row.recommendation))

    # (e) Hàng cuối 50/50: SPEI-3 theo thời gian (đường) | Phân bố cấp độ hạn (cột ngang)
    scope_label = (
        "Toàn ĐBSCL (13 tỉnh)"
        if len(selected_provinces) == len(STANDARD_PROVINCES)
        else f"{len(selected_provinces)} tỉnh đã chọn"
    )
    col_ts, col_dist = st.columns(2, gap="medium")
    with col_ts:
        with st.container(border=True):
            card_panel_header("📈 SPEI-3 theo thời gian", scope_label)
            st.plotly_chart(
                build_timeseries_chart(
                    filtered_df,
                    model_col=selected_model,
                    scope_label=scope_label,
                ),
                width="stretch",
            )
    with col_dist:
        with st.container(border=True):
            card_panel_header("📊 Phân bố cấp độ hạn", f"{start_ym} → {end_ym}")
            st.plotly_chart(
                build_severity_distribution_chart(filtered_df, model_col=selected_model),
                width="stretch",
            )

    # Compact summary metrics + province table (keeps full regional stats & AppTest assertions)
    valid_vals = filtered_df[selected_model].dropna()
    summary_df = summarize_provinces(filtered_df, model=selected_model)
    if not valid_vals.empty:
        avg_spei = float(valid_vals.mean())
        overall_severity, _ = classify_spei3(avg_spei)
        drought_rate = float((valid_vals <= -0.5).mean() * 100.0)
        driest_prov = summary_df.iloc[0]["Tỉnh"] if not summary_df.empty else "—"
        driest_val = f"{summary_df.iloc[0]['SPEI-3 TB']:.2f}" if not summary_df.empty else "—"

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("SPEI-3 trung bình kỳ lọc", f"{avg_spei:.2f}")
        m2.metric("Mức độ chung", overall_severity)
        m3.metric("Tỉ lệ ô lưới hạn (≤ -0.5)", f"{drought_rate:.1f}%")
        m4.metric("Tỉnh khô hạn nhất", driest_prov, delta=f"SPEI-3: {driest_val}")

    with st.expander("📋 Bảng tổng hợp chi tiết 13 tỉnh", expanded=False):
        if summary_df.empty:
            empty_state("Không có dữ liệu tổng hợp tỉnh cho bộ lọc hiện tại.")
        else:
            st.dataframe(summary_df.drop(columns=["Màu"]), width="stretch", hide_index=True)


render_monitor_page()
