"""Engine suy luận thời gian thực mô hình XGBoost Basin-Aware v2 (ĐBSCL)."""

from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from drought_prediction.analytics.recommendations import COASTAL_PROVINCES

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models" / "basin_aware_v2"
DEFAULT_GOLD_PARQUET = PROJECT_ROOT / "data" / "gold" / "gold_drought_features_basin_aware.parquet"

# Đúng 29 đặc trưng đầu vào khớp 100% với notebooks/04_model_xgboost.ipynb
BASIN_V2_FEATURES: list[str] = [
    "latitude",
    "longitude",
    "temp_mean_celsius",
    "precip_monthly_mm",
    "water_balance_mm",
    "soil_moisture_surface",
    "soil_moisture_rootzone",
    "spi_3m",
    "spei_3m",
    "precip_lag_1m",
    "precip_lag_2m",
    "spei_3m_lag_1m",
    "spei_3m_lag_2m",
    "upstream_precip_mm",
    "upstream_pet_mm",
    "upstream_swvl1",
    "upstream_spei_3m",
    "upstream_precip_lag_1m",
    "upstream_precip_lag_2m",
    "upstream_precip_lag_3m",
    "upstream_spei_3m_lag_1m",
    "upstream_spei_3m_lag_2m",
    "enso_oni",
    "enso_oni_lag_1m",
    "enso_oni_lag_2m",
    "hydro_sin",
    "hydro_cos",
    "is_dry_inflow_season",
    "is_coastal_zone",
]

DRY_INFLOW_MONTHS = {2, 3, 4, 5}
TARGET_COL = "spei_3m"
DEFAULT_MODEL_NAME = "XGBoost Basin-Aware v2"

# Chuẩn hóa tên mô hình đầu vào
MODEL_ALIASES: dict[str, str] = {
    "xgboost": DEFAULT_MODEL_NAME,
    "xgboost v2": DEFAULT_MODEL_NAME,
    "xgboost basin-aware v2": DEFAULT_MODEL_NAME,
    "xgb": DEFAULT_MODEL_NAME,
    "xgb v2": DEFAULT_MODEL_NAME,
}

AVAILABLE_MODELS: list[str] = [DEFAULT_MODEL_NAME]


def _is_streamlit_running() -> bool:
    try:
        import streamlit as st
        return bool(st.runtime.exists())
    except Exception:
        return False


def _load_basin_v2_models_impl(models_dir_str: str) -> dict[str, Any]:
    """Nạp duy nhất mô hình XGBoost Basin-Aware v2 từ định dạng UBJSON (.ubj)."""
    mdir = Path(models_dir_str)
    xgb_path = mdir / "xgboost_basin_v2.ubj"
    if not xgb_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp mô hình XGBoost Basin-Aware v2: {xgb_path}")

    xgb_model = XGBRegressor()
    xgb_model.load_model(xgb_path)

    return {
        "xgb": xgb_model,
        "features": list(BASIN_V2_FEATURES),
        "models_dir": str(mdir),
        "model_path": str(xgb_path),
    }


@lru_cache(maxsize=2)
def _load_models_lru(models_dir_str: str) -> dict[str, Any]:
    return _load_basin_v2_models_impl(models_dir_str)


def _load_gold_data_impl(parquet_path_str: str) -> pd.DataFrame:
    path = Path(parquet_path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu Gold Basin-Aware: {path}")
    df = pd.read_parquet(path)
    df["valid_time"] = pd.to_datetime(df["valid_time"])
    df = df.sort_values(["latitude", "longitude", "valid_time"]).reset_index(drop=True)
    return df


@lru_cache(maxsize=2)
def _load_gold_data_lru(parquet_path_str: str) -> pd.DataFrame:
    return _load_gold_data_impl(parquet_path_str)


def load_basin_v2_models(models_dir: str | Path = DEFAULT_MODELS_DIR) -> dict[str, Any]:
    """Nạp mô hình XGBoost Basin-Aware v2 với cache tự động (Streamlit cache_resource hoặc LRU)."""
    mdir_str = str(Path(models_dir).resolve())
    if _is_streamlit_running():
        import streamlit as st

        @st.cache_resource(show_spinner="Đang nạp mô hình XGBoost Basin-Aware v2...")
        def _st_cached_models(path_key: str) -> dict[str, Any]:
            return _load_basin_v2_models_impl(path_key)

        return _st_cached_models(mdir_str)
    return _load_models_lru(mdir_str)


def load_basin_gold_data(parquet_path: str | Path = DEFAULT_GOLD_PARQUET) -> pd.DataFrame:
    """Nạp bảng dữ liệu Gold Basin-Aware (100,082 dòng × 33 cột) có cache."""
    path_str = str(Path(parquet_path).resolve())
    if _is_streamlit_running():
        import streamlit as st

        @st.cache_data(show_spinner="Đang nạp dữ liệu khí tượng thủy văn ĐBSCL...")
        def _st_cached_gold(path_key: str) -> pd.DataFrame:
            return _load_gold_data_impl(path_key)

        return _st_cached_gold(path_str)
    return _load_gold_data_lru(path_str)


def normalize_model_name(model_name: str) -> str:
    """Chuẩn hóa tên mô hình sang định danh chính thức."""
    key = str(model_name).strip().lower()
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    raise ValueError(
        f"Mô hình '{model_name}' không được hỗ trợ. Hệ thống sử dụng: {AVAILABLE_MODELS}"
    )


def ensure_basin_v2_features(df: pd.DataFrame) -> pd.DataFrame:
    """Đảm bảo DataFrame có đầy đủ 29 đặc trưng chuẩn theo đúng thứ tự của Basin-Aware v2."""
    out = df.copy()
    if "valid_time" in out.columns:
        out["valid_time"] = pd.to_datetime(out["valid_time"])
        if "month" not in out.columns:
            out["month"] = out["valid_time"].dt.month.astype("int32")
        if "year" not in out.columns:
            out["year"] = out["valid_time"].dt.year.astype("int32")

    if "month" in out.columns:
        if "hydro_sin" not in out.columns:
            out["hydro_sin"] = np.sin(2.0 * np.pi * out["month"] / 12.0)
        if "hydro_cos" not in out.columns:
            out["hydro_cos"] = np.cos(2.0 * np.pi * out["month"] / 12.0)
        if "is_dry_inflow_season" not in out.columns:
            out["is_dry_inflow_season"] = out["month"].isin(DRY_INFLOW_MONTHS).astype("int8")

    if "is_coastal_zone" not in out.columns and "province" in out.columns:
        out["is_coastal_zone"] = out["province"].isin(COASTAL_PROVINCES).astype("int8")

    missing = [c for c in BASIN_V2_FEATURES if c not in out.columns]
    if missing:
        raise ValueError(f"Thiếu {len(missing)} đặc trưng đầu vào Basin-Aware v2: {missing}")
    return out


def _apply_scenario_perturbations(
    df_month: pd.DataFrame,
    upstream_precip_pct: float = 0.0,
    enso_oni_override: float | None = None,
    pet_pct: float = 0.0,
    upstream_wb_3m_std: float = 340.0,
) -> pd.DataFrame:
    """Áp dụng biến động kịch bản thượng nguồn Mê Kông, ENSO ONI và bốc thoát hơi (PET) có nhất quán vật lý."""
    df = df_month.copy()
    up_pct = float(upstream_precip_pct or 0.0)
    p_pct = float(pet_pct or 0.0)

    if up_pct == 0.0 and p_pct == 0.0 and enso_oni_override is None:
        return df

    # 1. Biến động lượng mưa thượng nguồn Mê Kông (%)
    delta_up_precip = np.zeros(len(df), dtype=np.float64)
    if up_pct != 0.0:
        up_factor = max(0.0, 1.0 + up_pct / 100.0)
        lag1_factor = max(0.0, 1.0 + 0.75 * up_pct / 100.0)
        lag2_factor = max(0.0, 1.0 + 0.50 * up_pct / 100.0)
        lag3_factor = max(0.0, 1.0 + 0.25 * up_pct / 100.0)

        old_up_p = df["upstream_precip_mm"].to_numpy(dtype=np.float64)
        new_up_p = old_up_p * up_factor
        delta_up_precip = new_up_p - old_up_p

        df["upstream_precip_mm"] = new_up_p
        df["upstream_precip_lag_1m"] = df["upstream_precip_lag_1m"].to_numpy(dtype=np.float64) * lag1_factor
        df["upstream_precip_lag_2m"] = df["upstream_precip_lag_2m"].to_numpy(dtype=np.float64) * lag2_factor
        df["upstream_precip_lag_3m"] = df["upstream_precip_lag_3m"].to_numpy(dtype=np.float64) * lag3_factor

        df["upstream_swvl1"] = np.clip(
            df["upstream_swvl1"].to_numpy(dtype=np.float64) * (1.0 + 0.18 * up_pct / 100.0),
            0.05,
            0.55,
        )

    # 2. Biến động bốc thoát hơi tiềm năng PET (%)
    delta_up_pet = np.zeros(len(df), dtype=np.float64)
    if p_pct != 0.0:
        pet_factor = max(0.1, 1.0 + p_pct / 100.0)
        old_up_pet = df["upstream_pet_mm"].to_numpy(dtype=np.float64)
        new_up_pet = old_up_pet * pet_factor
        delta_up_pet = new_up_pet - old_up_pet
        df["upstream_pet_mm"] = new_up_pet

        local_pet_est = np.maximum(
            df["precip_monthly_mm"].to_numpy(dtype=np.float64)
            - df["water_balance_mm"].to_numpy(dtype=np.float64),
            10.0,
        )
        delta_local_pet = local_pet_est * (p_pct / 100.0)
        df["water_balance_mm"] = df["water_balance_mm"].to_numpy(dtype=np.float64) - delta_local_pet

        df["temp_mean_celsius"] = df["temp_mean_celsius"].to_numpy(dtype=np.float64) + 0.035 * p_pct
        df["soil_moisture_surface"] = np.clip(
            df["soil_moisture_surface"].to_numpy(dtype=np.float64) * (1.0 - 0.12 * p_pct / 100.0),
            0.05,
            0.55,
        )
        df["soil_moisture_rootzone"] = np.clip(
            df["soil_moisture_rootzone"].to_numpy(dtype=np.float64) * (1.0 - 0.08 * p_pct / 100.0),
            0.05,
            0.55,
        )

    # Cập nhật nhất quán chỉ số SPEI-3 thượng nguồn khi mưa hoặc PET thượng nguồn thay đổi
    if up_pct != 0.0 or p_pct != 0.0:
        delta_up_spei = (2.25 * (delta_up_precip - delta_up_pet)) / max(upstream_wb_3m_std, 1.0)
        df["upstream_spei_3m"] = np.clip(
            df["upstream_spei_3m"].to_numpy(dtype=np.float64) + delta_up_spei,
            -3.5,
            3.5,
        )
        df["upstream_spei_3m_lag_1m"] = np.clip(
            df["upstream_spei_3m_lag_1m"].to_numpy(dtype=np.float64) + 0.65 * delta_up_spei,
            -3.5,
            3.5,
        )
        df["upstream_spei_3m_lag_2m"] = np.clip(
            df["upstream_spei_3m_lag_2m"].to_numpy(dtype=np.float64) + 0.35 * delta_up_spei,
            -3.5,
            3.5,
        )

    # 3. Ghi đè chỉ số ENSO ONI (El Niño / La Niña)
    if enso_oni_override is not None:
        oni_target = float(np.clip(enso_oni_override, -3.0, 3.0))
        oni_shift = oni_target - df["enso_oni"].to_numpy(dtype=np.float64)
        df["enso_oni"] = oni_target
        df["enso_oni_lag_1m"] = np.clip(
            df["enso_oni_lag_1m"].to_numpy(dtype=np.float64) + 0.70 * oni_shift,
            -3.0,
            3.0,
        )
        df["enso_oni_lag_2m"] = np.clip(
            df["enso_oni_lag_2m"].to_numpy(dtype=np.float64) + 0.40 * oni_shift,
            -3.0,
            3.0,
        )

    return df


def _predict_delta_xgb(df_features: pd.DataFrame, bundle: dict[str, Any]) -> np.ndarray:
    """Suy luận phần dư `pred_delta_spei` bằng XGBoost Basin-Aware v2."""
    X_tab = df_features[BASIN_V2_FEATURES]
    return np.asarray(bundle["xgb"].predict(X_tab), dtype=np.float64)


def _classify_wmo_code(val: float) -> tuple[str, str]:
    if pd.isna(val):
        return ("N/A", "Chưa có dữ liệu")
    if val > -0.5:
        return ("D0", "Bình thường / Ẩm")
    if val > -1.0:
        return ("D1", "Hạn nhẹ")
    if val > -1.5:
        return ("D2", "Hạn vừa")
    if val > -2.0:
        return ("D3", "Hạn nặng")
    return ("D4", "Hạn cực đoan")


def run_scenario_forecast(
    df_month: pd.DataFrame,
    model_name: str = DEFAULT_MODEL_NAME,
    upstream_precip_pct: float = 0.0,
    enso_oni_override: float | None = None,
    pet_pct: float = 0.0,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    history_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Chạy suy luận dự báo SPEI-3 tháng kế tiếp (`t+1`) theo kịch bản thượng nguồn Mê Kông & ENSO.

    Mô hình XGBoost Basin-Aware v2 suy luận phần dư ``pred_delta_spei`` trên 29 đặc trưng
    và hoàn nguyên: ``pred_spei_3m = spei_3m + pred_delta_spei``.
    """
    _ = history_df  # Giữ tham số tương thích ngược với caller cũ
    if df_month is None or df_month.empty:
        return pd.DataFrame()

    canonical_model = normalize_model_name(model_name)
    bundle = load_basin_v2_models(models_dir=models_dir)
    base_df = ensure_basin_v2_features(df_month).reset_index(drop=True)

    # Suy luận baseline (không biến động kịch bản)
    base_pred_delta = _predict_delta_xgb(base_df, bundle)

    is_perturbed = (
        float(upstream_precip_pct or 0.0) != 0.0
        or float(pet_pct or 0.0) != 0.0
        or enso_oni_override is not None
    )

    if is_perturbed:
        scen_df = _apply_scenario_perturbations(
            base_df,
            upstream_precip_pct=upstream_precip_pct,
            enso_oni_override=enso_oni_override,
            pet_pct=pet_pct,
        )
        scen_pred_delta = _predict_delta_xgb(scen_df, bundle)
    else:
        scen_df = base_df
        scen_pred_delta = base_pred_delta

    cur_spei = base_df[TARGET_COL].to_numpy(dtype=np.float64)

    # Hoàn nguyên SPEI-3 tháng t+1: pred_spei_3m = spei_3m + pred_delta_spei
    base_pred_spei = cur_spei + base_pred_delta
    scen_pred_spei = cur_spei + scen_pred_delta

    keep_cols = [
        c
        for c in [
            "valid_time",
            "year",
            "month",
            "latitude",
            "longitude",
            "province",
            "is_coastal_zone",
            "spei_3m",
            "temp_mean_celsius",
            "precip_monthly_mm",
            "upstream_precip_mm",
            "upstream_pet_mm",
            "upstream_spei_3m",
            "enso_oni",
        ]
        if c in scen_df.columns
    ]
    result = scen_df[keep_cols].copy()
    if "valid_time" in result.columns:
        result["target_time"] = pd.to_datetime(result["valid_time"]) + pd.offsets.MonthBegin(1)

    result["model_name"] = canonical_model
    result["baseline_pred_delta_spei"] = base_pred_delta
    result["baseline_pred_spei_3m"] = base_pred_spei
    result["pred_delta_spei"] = scen_pred_delta
    result["pred_spei_3m"] = scen_pred_spei
    result["pred_xgb"] = scen_pred_spei
    result["scenario_impact_spei"] = scen_pred_spei - base_pred_spei

    wmo_classified = [_classify_wmo_code(v) for v in scen_pred_spei]
    result["wmo_code"] = [x[0] for x in wmo_classified]
    result["wmo_level"] = [x[1] for x in wmo_classified]
    return result


def run_multistep_forecast(
    df_month: pd.DataFrame,
    months_ahead: int = 3,
    upstream_precip_pct: float = 0.0,
    enso_oni_override: float | None = None,
    pet_pct: float = 0.0,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
) -> pd.DataFrame:
    """Dự báo cuộn (recursive roll-forward) từ `t+1` đến `t+months_ahead` bằng XGBoost Basin-Aware v2."""
    if df_month is None or df_month.empty:
        return pd.DataFrame()
    steps = max(1, int(months_ahead))
    cur_df = ensure_basin_v2_features(df_month).reset_index(drop=True)
    frames: list[pd.DataFrame] = []

    for step in range(1, steps + 1):
        step_res = run_scenario_forecast(
            df_month=cur_df,
            model_name=DEFAULT_MODEL_NAME,
            upstream_precip_pct=upstream_precip_pct,
            enso_oni_override=enso_oni_override,
            pet_pct=pet_pct,
            models_dir=models_dir,
        )
        step_res["horizon_step"] = step
        frames.append(step_res)

        if step < steps:
            next_df = cur_df.copy()
            next_df["spei_3m_lag_2m"] = cur_df["spei_3m_lag_1m"].to_numpy(dtype=np.float64)
            next_df["spei_3m_lag_1m"] = cur_df["spei_3m"].to_numpy(dtype=np.float64)
            next_df["spei_3m"] = np.clip(step_res["pred_spei_3m"].to_numpy(dtype=np.float64), -3.5, 3.5)
            if "valid_time" in next_df.columns:
                next_time = pd.to_datetime(next_df["valid_time"]) + pd.offsets.MonthBegin(1)
                next_df["valid_time"] = next_time
                next_df["year"] = next_time.dt.year.astype("int32")
                next_df["month"] = next_time.dt.month.astype("int32")
                next_df["hydro_sin"] = np.sin(2.0 * np.pi * next_df["month"] / 12.0)
                next_df["hydro_cos"] = np.cos(2.0 * np.pi * next_df["month"] / 12.0)
                next_df["is_dry_inflow_season"] = next_df["month"].isin(DRY_INFLOW_MONTHS).astype("int8")
            cur_df = next_df

    return pd.concat(frames, ignore_index=True)


def summarize_scenario_result(forecast_df: pd.DataFrame) -> dict[str, Any]:
    """Tổng hợp các chỉ số KPI toàn vùng và cấp tỉnh từ kết quả `run_scenario_forecast`."""
    if forecast_df is None or forecast_df.empty:
        return {
            "avg_pred_spei": float("nan"),
            "avg_baseline_spei": float("nan"),
            "avg_impact_spei": 0.0,
            "drought_provinces_count": 0,
            "severe_cells_count": 0,
            "total_cells": 0,
            "province_summary": pd.DataFrame(),
        }

    avg_pred = float(forecast_df["pred_spei_3m"].mean())
    avg_base = float(forecast_df["baseline_pred_spei_3m"].mean())
    avg_impact = float(forecast_df["scenario_impact_spei"].mean())
    severe_cells = int((forecast_df["pred_spei_3m"] <= -1.5).sum())

    if "province" in forecast_df.columns:
        prov_df = (
            forecast_df.groupby("province", as_index=False)
            .agg(
                current_spei=("spei_3m", "mean"),
                baseline_spei=("baseline_pred_spei_3m", "mean"),
                pred_spei=("pred_spei_3m", "mean"),
                impact_spei=("scenario_impact_spei", "mean"),
                grid_cells=("pred_spei_3m", "count"),
            )
            .sort_values("pred_spei", ascending=True)
            .reset_index(drop=True)
        )
        prov_wmo = [_classify_wmo_code(v) for v in prov_df["pred_spei"]]
        prov_df["wmo_code"] = [x[0] for x in prov_wmo]
        prov_df["wmo_level"] = [x[1] for x in prov_wmo]
        drought_provinces = int((prov_df["pred_spei"] <= -0.5).sum())
    else:
        prov_df = pd.DataFrame()
        drought_provinces = 0

    return {
        "avg_pred_spei": avg_pred,
        "avg_baseline_spei": avg_base,
        "avg_impact_spei": avg_impact,
        "drought_provinces_count": drought_provinces,
        "severe_cells_count": severe_cells,
        "total_cells": int(len(forecast_df)),
        "province_summary": prov_df,
    }


def generate_future_forecasts(
    gold_df: pd.DataFrame | None = None,
    grid_provinces: pd.DataFrame | None = None,
    target_year: int = 2026,
    months_ahead: int = 1,
    model_name: str = DEFAULT_MODEL_NAME,
    upstream_precip_pct: float = 0.0,
    enso_oni_override: float | None = None,
    pet_pct: float = 0.0,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
) -> pd.DataFrame:
    """Chạy dự báo từ tháng mới nhất trong bảng Gold Basin-Aware (`t+1` hoặc `t+1..t+3`)."""
    _ = (grid_provinces, target_year)
    normalize_model_name(model_name)
    df = gold_df if (gold_df is not None and not gold_df.empty) else load_basin_gold_data()
    if df.empty:
        return pd.DataFrame()
    latest_time = pd.to_datetime(df["valid_time"]).max()
    df_latest = df[pd.to_datetime(df["valid_time"]) == latest_time].copy()
    if int(months_ahead) <= 1:
        return run_scenario_forecast(
            df_latest,
            model_name=model_name,
            upstream_precip_pct=upstream_precip_pct,
            enso_oni_override=enso_oni_override,
            pet_pct=pet_pct,
            models_dir=models_dir,
        )
    return run_multistep_forecast(
        df_latest,
        months_ahead=months_ahead,
        upstream_precip_pct=upstream_precip_pct,
        enso_oni_override=enso_oni_override,
        pet_pct=pet_pct,
        models_dir=models_dir,
    )
