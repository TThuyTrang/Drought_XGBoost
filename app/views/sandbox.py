"""Live scenario predictor & simulation log view (requires run_sandbox_predict)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui.data_cache import get_predictor_bundle
from app.ui.guards import require_page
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
        f"Đã áp kịch bản **{SSP_SCENARIOS[ssp_name]['label']}**: "
        f"Nhiệt độ `{cur_temp:.2f}°C → {new_temp:.2f}°C` · "
        f"Lượng mưa `{cur_precip:.2f} mm → {new_precip:.2f} mm`."
    )


def _reset_baseline_callback(province: str, bundle: ModelBundle) -> None:
    _sync_baseline_into_state(province, bundle, force=True)


def render_sandbox_page() -> None:
    """Render the Dự báo thử page for live inference and scenario persistence."""
    user = require_page("run_sandbox_predict")

    st.title("🧪 Dự báo Thử & Mô phỏng Kịch bản Hạn hán")
    st.caption(
        "Chạy suy luận trực tiếp trên 3 mô hình đã huấn luyện (XGBoost, Random Forest, LSTM) "
        "và tổ hợp Weighted Ensemble."
    )

    try:
        bundle = get_predictor_bundle()
    except FileNotFoundError as exc:
        st.error(f"Không thể nạp bộ mô hình dự báo: {exc}")
        return

    default_prov = user.get("province") if user.get("province") in STANDARD_PROVINCES else "Cà Mau"
    default_idx = list(STANDARD_PROVINCES).index(default_prov)

    selected_province = st.selectbox(
        "Chọn tỉnh mô phỏng (13 tỉnh ĐBSCL)",
        options=list(STANDARD_PROVINCES),
        index=default_idx,
        key="sandbox_province",
    )

    baseline = _sync_baseline_into_state(selected_province, bundle)
    st.caption(
        f"Giá trị nền lấy từ trung bình ô lưới của **{selected_province}** tại tháng gần nhất "
        f"`{baseline['base_month']}` (LPA mưa cùng tháng: `{baseline['lpa_precip_mm']:.1f} mm`)."
    )

    # 3 SSP quick-adjustment buttons + reset baseline
    st.subheader("Điều chỉnh nhanh theo kịch bản khí hậu (SSP)")
    btn_cols = st.columns(4)
    for col, ssp_key in zip(btn_cols[:3], ("SSP1-2.6", "SSP2-4.5", "SSP5-8.5")):
        with col:
            st.button(
                str(SSP_SCENARIOS[ssp_key]["label"]),
                key=f"sandbox_ssp_{ssp_key}",
                on_click=_apply_ssp_callback,
                args=(ssp_key,),
            )
    with btn_cols[3]:
        st.button(
            "↺ Khôi phục nền",
            key="sandbox_reset_baseline",
            on_click=_reset_baseline_callback,
            args=(selected_province, bundle),
        )

    st.caption(
        "⚠️ Lưu ý: Các kịch bản SSP1-2.6, SSP2-4.5, SSP5-8.5 là mô phỏng điều chỉnh độ nhạy "
        "đơn giản hóa trên giá trị đầu vào, không phải số liệu khí hậu chính thức của IPCC."
    )

    if st.session_state.get("sandbox_ssp_banner"):
        st.info(st.session_state["sandbox_ssp_banner"])

    # 4 climate/hydrology numeric inputs
    st.subheader("Thông số đầu vào mô phỏng")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        temp_c = st.number_input(
            "Nhiệt độ TB (°C)",
            min_value=INPUT_BOUNDS["temp_c"][0],
            max_value=INPUT_BOUNDS["temp_c"][1],
            step=0.1,
            format="%.2f",
            key="sandbox_temp_c",
        )
    with c2:
        precip_mm = st.number_input(
            "Lượng mưa tháng (mm)",
            min_value=INPUT_BOUNDS["precip_mm"][0],
            max_value=INPUT_BOUNDS["precip_mm"][1],
            step=5.0,
            format="%.2f",
            key="sandbox_precip_mm",
        )
    with c3:
        soil_surface = st.number_input(
            "Ẩm đất bề mặt (m³/m³)",
            min_value=INPUT_BOUNDS["soil_surface"][0],
            max_value=INPUT_BOUNDS["soil_surface"][1],
            step=0.01,
            format="%.3f",
            key="sandbox_soil_surface",
        )
    with c4:
        soil_root = st.number_input(
            "Ẩm đất tầng rễ (m³/m³)",
            min_value=INPUT_BOUNDS["soil_root"][0],
            max_value=INPUT_BOUNDS["soil_root"][1],
            step=0.01,
            format="%.3f",
            key="sandbox_soil_root",
        )

    if st.button("🔮 Dự báo ngay", type="primary", key="sandbox_predict_btn"):
        try:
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

    result = st.session_state.get("sandbox_last_result")
    if isinstance(result, dict) and result.get("province") == selected_province:
        st.divider()
        st.subheader(f"Kết quả dự báo SPEI-3 tháng tới — {selected_province}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Weighted Ensemble", f"{result['spei3_ensemble']:.3f}")
        m2.metric("XGBoost", f"{result['spei3_xgb']:.3f}")
        m3.metric("Random Forest", f"{result['spei3_rf']:.3f}")
        m4.metric("LSTM", f"{result['spei3_lstm']:.3f}")

        r1, r2, r3 = st.columns(3)
        r1.metric("Mức độ hạn dự báo", result["severity"])
        r2.metric(
            "Thiếu hụt mưa so với LPA",
            f"{result['lpa_deficit_pct']:+.1f}%",
            help=f"So với lượng mưa trung bình nhiều năm tháng {baseline['base_month'][5:]} ({result['lpa_precip_mm']:.1f} mm).",
        )
        r3.metric(
            "Độ phân tán giữa các mô hình",
            f"{result['model_min']:.2f} → {result['model_max']:.2f}",
            delta=f"Chênh lệch: {result['model_spread']:.2f}",
            delta_color="off",
        )

        st.info(f"**Khuyến nghị canh tác:** {result['recommendation']}")

        # Save scenario button ONLY shown when can(user, "save_scenario", selected_province)
        if can(user, "save_scenario", province=selected_province):
            st.subheader("💾 Lưu kịch bản mô phỏng")
            note_val = st.text_input(
                "Ghi chú kịch bản",
                value="",
                placeholder="Ví dụ: Kiểm tra kịch bản khô hạn SSP5-8.5 đầu mùa khô...",
                key="sandbox_save_note",
            )
            if st.button("Lưu kịch bản", type="secondary", key="sandbox_save_btn"):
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

    # Saved scenarios table (ADMIN & OFFICER only, scoped by permission, never cached)
    if can(user, "view_scenarios"):
        st.divider()
        st.subheader("📚 Kịch bản mô phỏng đã lưu")
        saved_rows = list_scenarios(user)
        if not saved_rows:
            st.info("Chưa có kịch bản nào được lưu trong phạm vi quyền của bạn.")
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
