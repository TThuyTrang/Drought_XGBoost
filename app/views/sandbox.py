"""Trang 6 – Dự báo thử (bố cục 42/58, 2x2 thông số + 3 thẻ SSP trái, kết quả Ensemble phải)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui.components import (
    card_panel_header,
    empty_state,
    ensemble_result_hero_card,
    glass_card,
    model_spread_bar,
    page_header,
    role_badge,
    severity_badge,
    ssp_selector_card,
)
from app.ui.data_cache import get_predictor_bundle
from app.ui.guards import require_page
from app.ui.theme import SEVERITY_COLORS
from drought_prediction.auth.permissions import PermissionDenied, can
from drought_prediction.data.provinces import STANDARD_PROVINCES
from drought_prediction.inference.predictor import (
    INPUT_BOUNDS,
    SSP_SCENARIOS,
    ModelBundle,
    apply_ssp,
    get_province_baseline,
    predict_scenario,
)
from drought_prediction.services.scenarios import list_scenarios, save_scenario

_SSP_CARDS: tuple[tuple[str, str, str, str], ...] = (
    ("SSP1-2.6", "Bền vững", "+0.5°C · -2% mưa", "#16A34A"),
    ("SSP2-4.5", "Trung bình", "+1.1°C · -10% mưa", "#EA580C"),
    ("SSP5-8.5", "Phát thải cao", "+1.8°C · -20% mưa", "#DC2626"),
)


def _clamp(val: float, key: str) -> float:
    low, high = INPUT_BOUNDS[key]
    return float(min(max(val, low), high))


def _sync_baseline_into_state(province: str, bundle: ModelBundle, *, force: bool = False) -> dict:
    baseline = get_province_baseline(province, bundle=bundle)
    if force or st.session_state.get("sandbox_active_province") != province:
        st.session_state["sandbox_active_province"] = province
        st.session_state["sandbox_temp_c"] = _clamp(baseline["temp_c"], "temp_c")
        st.session_state["sandbox_precip_mm"] = _clamp(baseline["precip_mm"], "precip_mm")
        st.session_state["sandbox_soil_surface"] = _clamp(baseline["soil_surface"], "soil_surface")
        st.session_state["sandbox_soil_root"] = _clamp(baseline["soil_root"], "soil_root")
        st.session_state["sandbox_scenario_name"] = "Nền mặc định"
        st.session_state["sandbox_ssp_banner"] = None
        st.session_state["sandbox_last_result"] = None
    return baseline


def _apply_ssp_callback(ssp_name: str) -> None:
    cur_temp = float(st.session_state["sandbox_temp_c"])
    cur_precip = float(st.session_state["sandbox_precip_mm"])
    new_temp, new_precip = apply_ssp(ssp_name, cur_temp, cur_precip)
    new_temp = _clamp(new_temp, "temp_c")
    new_precip = _clamp(new_precip, "precip_mm")

    st.session_state["sandbox_temp_c"] = round(new_temp, 2)
    st.session_state["sandbox_precip_mm"] = round(new_precip, 2)
    st.session_state["sandbox_scenario_name"] = ssp_name
    st.session_state["sandbox_ssp_banner"] = (
        f"Giá trị sau điều chỉnh ({SSP_SCENARIOS[ssp_name]['label']}): "
        f"Nhiệt độ `{cur_temp:.2f}°C → {new_temp:.2f}°C` · "
        f"Lượng mưa `{cur_precip:.1f} mm → {new_precip:.1f} mm`."
    )


def _reset_baseline_callback(province: str, bundle: ModelBundle) -> None:
    _sync_baseline_into_state(province, bundle, force=True)


def render_sandbox_page() -> None:
    """Render Trang 6 – Dự báo thử following 42/58 split layout spec (a–c)."""
    user = require_page("run_sandbox_predict")

    # (a) page_header
    page_header(
        "Dự báo thử",
        "Nhập thông số hoặc chọn kịch bản khí hậu",
        eyebrow="DroughtLens · Live Predictor & Kịch bản SSP",
        badge_html=role_badge(str(user.get("role") or "")),
    )

    try:
        bundle = get_predictor_bundle()
    except FileNotFoundError as exc:
        st.error(f"Không thể nạp bộ mô hình dự báo: {exc}")
        return

    default_prov = user.get("province") if user.get("province") in STANDARD_PROVINCES else "Cà Mau"
    default_idx = list(STANDARD_PROVINCES).index(default_prov)

    # (b) 42/58 split layout
    col_inputs, col_results = st.columns([42, 58], gap="medium")

    with col_inputs:
        with st.container(border=True):
            card_panel_header("🎛️ Thông số đầu vào", "Mặc định theo tháng nền gần nhất")

            selected_province = st.selectbox(
                "Tỉnh mô phỏng (13 tỉnh ĐBSCL)",
                options=list(STANDARD_PROVINCES),
                index=default_idx,
                key="sandbox_province",
            )
            baseline = _sync_baseline_into_state(selected_province, bundle)
            st.caption(
                f"Tháng nền: `{baseline['base_month']}` · "
                f"LPA mưa cùng tháng: `{baseline['lpa_precip_mm']:.1f} mm`"
            )

            # 2x2 grid of 4 inputs
            r1c1, r1c2 = st.columns(2, gap="small")
            with r1c1:
                temp_c = st.number_input(
                    "Nhiệt độ TB (°C)",
                    min_value=INPUT_BOUNDS["temp_c"][0],
                    max_value=INPUT_BOUNDS["temp_c"][1],
                    step=0.1,
                    format="%.2f",
                    key="sandbox_temp_c",
                )
            with r1c2:
                precip_mm = st.number_input(
                    "Lượng mưa tháng (mm)",
                    min_value=INPUT_BOUNDS["precip_mm"][0],
                    max_value=INPUT_BOUNDS["precip_mm"][1],
                    step=5.0,
                    format="%.2f",
                    key="sandbox_precip_mm",
                )

            r2c1, r2c2 = st.columns(2, gap="small")
            with r2c1:
                soil_surface = st.number_input(
                    "Độ ẩm đất bề mặt (m³/m³)",
                    min_value=INPUT_BOUNDS["soil_surface"][0],
                    max_value=INPUT_BOUNDS["soil_surface"][1],
                    step=0.01,
                    format="%.3f",
                    key="sandbox_soil_surface",
                )
            with r2c2:
                soil_root = st.number_input(
                    "Độ ẩm đất tầng rễ (m³/m³)",
                    min_value=INPUT_BOUNDS["soil_root"][0],
                    max_value=INPUT_BOUNDS["soil_root"][1],
                    step=0.01,
                    format="%.3f",
                    key="sandbox_soil_root",
                )

            st.caption("Kịch bản khí hậu (mô phỏng đơn giản hóa — không phải số liệu IPCC chính thức)")
            active_scen = st.session_state.get("sandbox_scenario_name", "Nền mặc định")
            sc_cols = st.columns(3, gap="small")
            for col, (ssp_key, ssp_title, ssp_delta, ssp_accent) in zip(sc_cols, _SSP_CARDS):
                with col:
                    ssp_selector_card(
                        ssp_key,
                        ssp_title,
                        ssp_delta,
                        ssp_accent,
                        selected=(active_scen == ssp_key),
                    )
                    st.button(
                        ssp_key,
                        key=f"sandbox_ssp_{ssp_key}",
                        on_click=_apply_ssp_callback,
                        args=(ssp_key,),
                        width="stretch",
                    )

            st.button(
                "↺ Khôi phục nền mặc định",
                key="sandbox_reset_baseline",
                on_click=_reset_baseline_callback,
                args=(selected_province, bundle),
                width="stretch",
            )

            banner = st.session_state.get("sandbox_ssp_banner")
            if banner:
                st.info(banner)
            else:
                st.caption(
                    f"Giá trị sau điều chỉnh: Nhiệt độ `{temp_c:.2f}°C` · "
                    f"Mưa `{precip_mm:.1f} mm` · Ẩm mặt `{soil_surface:.3f}` · Ẩm rễ `{soil_root:.3f}`"
                )

            if st.button("🔮 Dự báo ngay", type="primary", key="sandbox_predict_btn", width="stretch"):
                try:
                    with st.spinner("Đang chạy suy luận XGBoost, Random Forest, LSTM & Ensemble..."):
                        result = predict_scenario(
                            selected_province,
                            temp_c=temp_c,
                            precip_mm=precip_mm,
                            soil_surface=soil_surface,
                            soil_root=soil_root,
                            bundle=bundle,
                        )
                        st.session_state["sandbox_last_result"] = result
                except (ValueError, KeyError, FileNotFoundError) as exc:
                    st.error(str(exc))

    with col_results:
        result = st.session_state.get("sandbox_last_result")
        if not (isinstance(result, dict) and result.get("province") == selected_province):
            empty_state(
                "Chọn thông số đầu vào hoặc kịch bản SSP ở cột trái rồi bấm Dự báo ngay.",
                title="Chọn thông số và bấm Dự báo ngay",
                icon="🧪",
            )
        else:
            sev_label = str(result["severity"])
            sev_accent = SEVERITY_COLORS.get(sev_label, SEVERITY_COLORS["Không có dữ liệu"])

            # Large Ensemble hero card
            ensemble_result_hero_card(
                province=selected_province,
                spei_ensemble=float(result["spei3_ensemble"]),
                severity=sev_label,
                lpa_deficit_pct=float(result["lpa_deficit_pct"]),
                lpa_precip_mm=float(result["lpa_precip_mm"]),
            )

            # 3 mini model cards + Ensemble metric (keeps test assertion len(metric) >= 7)
            m1, m2, m3, m4 = st.columns(4, gap="small")
            m1.metric("Weighted Ensemble", f"{result['spei3_ensemble']:.3f}")
            m2.metric("XGBoost", f"{result['spei3_xgb']:.3f}")
            m3.metric("Random Forest", f"{result['spei3_rf']:.3f}")
            m4.metric("LSTM", f"{result['spei3_lstm']:.3f}")

            r1, r2, r3 = st.columns(3, gap="small")
            r1.metric("Mức độ hạn", sev_label)
            r2.metric("Thiếu hụt mưa LPA", f"{result['lpa_deficit_pct']:+.1f}%")
            r3.metric(
                "Độ phân tán giữa các mô hình",
                f"{result['model_min']:.2f} → {result['model_max']:.2f}",
                delta=f"Δ {result['model_spread']:.2f}",
                delta_color="off",
            )

            # Visual min-max model dispersion bar
            model_spread_bar(
                float(result["model_min"]),
                float(result["model_max"]),
                float(result["model_spread"]),
            )

            # Recommendation card
            glass_card(
                "Khuyến nghị canh tác & ứng phó",
                str(result["recommendation"]).replace("*", ""),
                subtitle=f"Kịch bản: {st.session_state.get('sandbox_scenario_name', 'Tùy chỉnh')}",
                accent=sev_accent,
                badge_html=severity_badge(sev_label),
            )

            # Save scenario button ONLY when can(save_scenario, selected_province)
            if can(user, "save_scenario", province=selected_province):
                with st.container(border=True):
                    card_panel_header("💾 Lưu kịch bản mô phỏng", f"Tỉnh {selected_province}")
                    n_col, b_col = st.columns([2.4, 1.2], vertical_alignment="bottom")
                    with n_col:
                        note_val = st.text_input(
                            "Ghi chú kịch bản",
                            value="",
                            placeholder="Ví dụ: Kiểm tra khô hạn SSP5-8.5 đầu mùa khô...",
                            key="sandbox_save_note",
                        )
                    with b_col:
                        if st.button(
                            "💾 Lưu kịch bản mô phỏng",
                            type="secondary",
                            key="sandbox_save_btn",
                            width="stretch",
                        ):
                            try:
                                saved = save_scenario(
                                    user,
                                    province=selected_province,
                                    temp_c=temp_c,
                                    precip_mm=precip_mm,
                                    soil_surface=soil_surface,
                                    soil_root=soil_root,
                                    scenario=st.session_state.get("sandbox_scenario_name", "Tùy chỉnh"),
                                    note=note_val,
                                    bundle=bundle,
                                )
                                st.success(
                                    f"Đã lưu kịch bản #{saved['id']} cho **{saved['province']}** "
                                    f"(Ensemble SPEI-3: `{saved['spei3_ensemble']:.3f}` — {saved['severity']})."
                                )
                                st.rerun()
                            except (PermissionDenied, ValueError) as exc:
                                st.error(str(exc))

    # (c) Bottom: Saved scenarios table (ADMIN & OFFICER only, never cached)
    if can(user, "view_scenarios"):
        st.markdown("")
        with st.container(border=True):
            card_panel_header("📚 Kịch bản đã lưu", "Dữ liệu trực tiếp từ cơ sở dữ liệu theo phân quyền")
            saved_rows = list_scenarios(user)
            if not saved_rows:
                empty_state(
                    "Chưa có kịch bản nào được lưu trong phạm vi quyền của bạn.",
                    title="Chưa có kịch bản đã lưu",
                    icon="🧪",
                )
            else:
                df_saved = pd.DataFrame(
                    [
                        {
                            "Mã": r["id"],
                            "Người lưu": r["username"],
                            "Tỉnh": r["province"],
                            "Kịch bản": r["scenario"],
                            "Nhiệt độ (°C)": round(r["temp_c"], 2),
                            "Mưa (mm)": round(r["precip_mm"], 1),
                            "Ẩm mặt": round(r["soil_surface"], 3),
                            "Ẩm rễ": round(r["soil_root"], 3),
                            "XGB": round(r["spei3_xgb"], 3),
                            "RF": round(r["spei3_rf"], 3),
                            "LSTM": round(r["spei3_lstm"], 3),
                            "Ensemble": round(r["spei3_ensemble"], 3),
                            "Mức độ": r["severity"],
                            "Thiếu hụt LPA (%)": round(r["lpa_deficit_pct"], 1),
                            "Ghi chú": r["note"],
                            "Thời gian": r["created_at"],
                        }
                        for r in saved_rows
                    ]
                )
                st.dataframe(df_saved, width="stretch", hide_index=True)


render_sandbox_page()
