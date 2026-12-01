"""Live multi-model SPEI-3 scenario predictor (XGBoost, Random Forest, LSTM, Weighted Ensemble).

This module is pure Python/ML (NEVER imports Streamlit so it can be unit-tested
independently and cached via ``st.cache_resource`` at the UI layer).

Feature handling for ``predict_scenario(province, temp_c, precip_mm, soil_surface, soil_root)``:
1. Baseline row: latest available monthly average across all grid cells in ``province``
   from ``data/gold/features/gold_drought_features.parquet`` (currently ``2025-12``).
2. Overridden directly by user inputs (4 features):
   - ``temp_mean_celsius`` <- ``temp_c``
   - ``precip_monthly_mm`` <- ``precip_mm``
   - ``soil_moisture_surface`` <- ``soil_surface``
   - ``soil_moisture_rootzone`` <- ``soil_root``
3. Recalculated derived features (using the exact rolling-3m anomaly formulation from
   ``notebooks/03_gold_feature_engineering.ipynb``):
   - ``water_balance_mm``: ``precip_mm - (base_pet + pet_temp_slope * (temp_c - base_temp))``
     where ``base_pet = base_precip - base_water_balance`` and ``pet_temp_slope`` is the
     positive temperature sensitivity of PET estimated from historical province/delta data.
   - ``spi_3m``: ``base_spi_3m + (precip_mm - base_precip) / (std_precip_roll_3m + 1e-6)``
   - ``spei_3m``: ``base_spei_3m + (new_water_balance - base_water_balance) / (std_wb_roll_3m + 1e-6)``
   - ``month_sin``, ``month_cos``: ``sin/cos(2 * pi * month / 12)``
4. Features KEPT UNCHANGED from the province's baseline row (9 features for XGB/LSTM,
   9 features for RF):
   - Temporal/spatial context: ``year`` (RF only), ``latitude``, ``longitude``,
     ``month_sin``, ``month_cos``.
   - Lag features from prior months (t-1, t-2): ``precip_lag_1m``, ``precip_lag_2m``,
     ``spei_3m_lag_1m``, ``spei_3m_lag_2m``.
   - For LSTM's 12-month input window ``(1, 12, 15)``: the 11 historical steps
     ``t-11 .. t-1`` are kept unchanged from the province's historical monthly means;
     only the final step ``t`` is updated with the 4 inputs + recalculated derived features,
     then scaled by ``models/lstm_scaler.pkl``.
"""

from __future__ import annotations

import math
import pickle
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from drought_prediction.analytics.drought_classifier import classify_spei3
from drought_prediction.analytics.recommendations import get_agricultural_recommendation
from drought_prediction.data.forecasts import (
    PROJECT_ROOT,
    load_forecasts,
    load_metrics,
)
from drought_prediction.data.provinces import STANDARD_PROVINCES, normalize_province

MODELS_DIR = PROJECT_ROOT / "models"
GOLD_FEATURES_PATH = PROJECT_ROOT / "data/gold/features/gold_drought_features.parquet"

XGB_MODEL_PATH = MODELS_DIR / "xgboost_spei3m.pkl"
RF_MODEL_PATH = MODELS_DIR / "random_forest_spei3m_forecast.joblib"
LSTM_MODEL_PATH = MODELS_DIR / "lstm_spei3m.pt"
LSTM_SCALER_PATH = MODELS_DIR / "lstm_scaler.pkl"

XGB_FEATURES: tuple[str, ...] = (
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
    "latitude",
    "longitude",
    "month_sin",
    "month_cos",
)

RF_FEATURES: tuple[str, ...] = (
    "year",
    "latitude",
    "longitude",
    "temp_mean_celsius",
    "precip_monthly_mm",
    "water_balance_mm",
    "soil_moisture_surface",
    "soil_moisture_rootzone",
    "spi_3m",
    "precip_lag_1m",
    "precip_lag_2m",
    "spei_3m_lag_1m",
    "spei_3m_lag_2m",
    "month_sin",
    "month_cos",
)

LSTM_FEATURES: tuple[str, ...] = XGB_FEATURES

# Explicitly exported for documentation/reporting
OVERRIDDEN_INPUT_FEATURES: tuple[str, ...] = (
    "temp_mean_celsius",
    "precip_monthly_mm",
    "soil_moisture_surface",
    "soil_moisture_rootzone",
)
RECALCULATED_DERIVED_FEATURES: tuple[str, ...] = (
    "water_balance_mm",
    "spi_3m",
    "spei_3m",
)
BASELINE_FIXED_FEATURES: tuple[str, ...] = (
    "year",
    "latitude",
    "longitude",
    "month_sin",
    "month_cos",
    "precip_lag_1m",
    "precip_lag_2m",
    "spei_3m_lag_1m",
    "spei_3m_lag_2m",
)

# Simplified SSP sensitivity presets (NOT official IPCC downscaled projections)
SSP_SCENARIOS: dict[str, dict[str, float | str]] = {
    "SSP1-2.6": {
        "temp_delta_c": 0.5,
        "precip_delta_pct": -2.0,
        "label": "SSP1-2.6 (+0.5°C / -2% mưa)",
    },
    "SSP2-4.5": {
        "temp_delta_c": 1.1,
        "precip_delta_pct": -10.0,
        "label": "SSP2-4.5 (+1.1°C / -10% mưa)",
    },
    "SSP5-8.5": {
        "temp_delta_c": 1.8,
        "precip_delta_pct": -20.0,
        "label": "SSP5-8.5 (+1.8°C / -20% mưa)",
    },
}

INPUT_BOUNDS: dict[str, tuple[float, float]] = {
    "temp_c": (20.0, 38.0),
    "precip_mm": (0.0, 700.0),
    "soil_surface": (0.02, 0.55),
    "soil_root": (0.02, 0.55),
}

DEFAULT_WEIGHTS: dict[str, float] = {
    "random_forest": 0.30542488190591804,
    "xgboost": 0.34856286313147955,
    "lstm": 0.3460122549626024,
}


class LSTMForecaster(nn.Module):
    """Exact PyTorch LSTM architecture saved in ``models/lstm_spei3m.pt``."""

    def __init__(self, n_features: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


@dataclass(frozen=True)
class ProvinceContext:
    """Pre-aggregated baseline, 12-month history, LPA, and scaling stats for one province."""

    province: str
    base_month: str
    latest_row: dict[str, float]
    history_window: pd.DataFrame
    lpa_precip_mm: float
    std_precip_roll_3m: float
    std_wb_roll_3m: float
    pet_temp_slope: float


@dataclass
class ModelBundle:
    """Loaded ML models, scaler, ensemble weights, and per-province feature contexts."""

    xgb_model: Any
    rf_model: Any
    lstm_model: LSTMForecaster
    lstm_scaler: Any
    lstm_features: tuple[str, ...]
    lstm_window: int
    lstm_target_idx: int
    weights: dict[str, float]
    province_contexts: dict[str, ProvinceContext]


_DEFAULT_BUNDLE_CACHE: ModelBundle | None = None


def apply_ssp(ssp_name: str, temp_c: float, precip_mm: float) -> tuple[float, float]:
    """Apply simplified SSP climate perturbation to ``(temp_c, precip_mm)``.

    - ``SSP1-2.6``: ``+0.5°C``, ``-2%`` rainfall
    - ``SSP2-4.5``: ``+1.1°C``, ``-10%`` rainfall
    - ``SSP5-8.5``: ``+1.8°C``, ``-20%`` rainfall
    """
    if ssp_name not in SSP_SCENARIOS:
        raise ValueError(
            f"Kịch bản SSP không hợp lệ: {ssp_name!r}. Hợp lệ: {tuple(SSP_SCENARIOS.keys())}."
        )
    spec = SSP_SCENARIOS[ssp_name]
    new_temp = float(temp_c) + float(spec["temp_delta_c"])
    new_precip = max(0.0, float(precip_mm) * (1.0 + float(spec["precip_delta_pct"]) / 100.0))
    return round(new_temp, 4), round(new_precip, 4)


def _check_required_files(
    xgb_path: Path,
    rf_path: Path,
    lstm_path: Path,
    scaler_path: Path,
    features_path: Path,
) -> None:
    missing = [
        str(p)
        for p in (xgb_path, rf_path, lstm_path, scaler_path, features_path)
        if not p.is_file()
    ]
    if missing:
        raise FileNotFoundError("Thiếu tệp model/dữ liệu cần thiết: " + ", ".join(missing))


def _load_ensemble_weights() -> dict[str, float]:
    try:
        metrics = load_metrics()
        raw = metrics.get("weighted_ensemble", {}).get("weights", {})
        if all(k in raw for k in ("xgboost", "random_forest", "lstm")):
            w = {k: float(raw[k]) for k in ("xgboost", "random_forest", "lstm")}
            total = sum(w.values())
            if total > 0:
                return {k: v / total for k, v in w.items()}
    except FileNotFoundError:
        pass
    return dict(DEFAULT_WEIGHTS)


def _build_province_contexts(
    features_path: Path,
    window: int,
) -> dict[str, ProvinceContext]:
    gold = pd.read_parquet(features_path)
    gold["valid_time"] = pd.to_datetime(gold["valid_time"])
    gold["lat_r"] = gold["latitude"].round(1)
    gold["lon_r"] = gold["longitude"].round(1)

    forecasts = load_forecasts()
    cell_prov = forecasts[["lat_r", "lon_r", "province"]].dropna().drop_duplicates()

    merged = gold.merge(cell_prov, on=["lat_r", "lon_r"], how="inner")
    if merged.empty:
        raise ValueError("Không thể ánh xạ ô lưới từ gold_drought_features.parquet sang 13 tỉnh.")

    feature_num_cols = [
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
    ]
    prov_monthly = (
        merged.groupby(["province", "year", "month", "valid_time"], as_index=False)[feature_num_cols]
        .mean()
        .sort_values(["province", "valid_time"])
        .reset_index(drop=True)
    )
    prov_monthly["month_sin"] = np.sin(2.0 * np.pi * prov_monthly["month"] / 12.0)
    prov_monthly["month_cos"] = np.cos(2.0 * np.pi * prov_monthly["month"] / 12.0)

    # Global fallback PET vs temperature slope (mm per +1°C)
    pet_all = prov_monthly["precip_monthly_mm"] - prov_monthly["water_balance_mm"]
    global_slope = float(np.polyfit(prov_monthly["temp_mean_celsius"], pet_all, 1)[0])
    global_slope = max(15.0, min(60.0, global_slope))

    contexts: dict[str, ProvinceContext] = {}
    for prov in STANDARD_PROVINCES:
        grp = prov_monthly.loc[prov_monthly["province"] == prov].sort_values("valid_time").copy()
        if len(grp) < window:
            continue

        latest = grp.iloc[-1]
        base_year = int(latest["year"])
        base_month_num = int(latest["month"])
        base_month = f"{base_year:04d}-{base_month_num:02d}"

        same_month_precip = grp.loc[grp["month"] == base_month_num, "precip_monthly_mm"]
        lpa_precip = float(same_month_precip.mean())

        precip_roll_3m = grp["precip_monthly_mm"].rolling(3, min_periods=3).sum().dropna()
        wb_roll_3m = grp["water_balance_mm"].rolling(3, min_periods=3).sum().dropna()
        std_precip_3m = float(precip_roll_3m.std()) if len(precip_roll_3m) > 1 else 250.0
        std_wb_3m = float(wb_roll_3m.std()) if len(wb_roll_3m) > 1 else 350.0

        pet_series = grp["precip_monthly_mm"] - grp["water_balance_mm"]
        prov_slope = float(np.polyfit(grp["temp_mean_celsius"], pet_series, 1)[0])
        if not math.isfinite(prov_slope) or prov_slope < 15.0:
            prov_slope = global_slope
        else:
            prov_slope = min(60.0, prov_slope)

        latest_dict = {col: float(latest[col]) for col in (*feature_num_cols, "year", "month", "month_sin", "month_cos")}
        hist_window = grp.tail(window).reset_index(drop=True)

        contexts[prov] = ProvinceContext(
            province=prov,
            base_month=base_month,
            latest_row=latest_dict,
            history_window=hist_window,
            lpa_precip_mm=lpa_precip,
            std_precip_roll_3m=max(1.0, std_precip_3m),
            std_wb_roll_3m=max(1.0, std_wb_3m),
            pet_temp_slope=prov_slope,
        )

    return contexts


def load_predictor_bundle(
    *,
    xgb_path: str | Path = XGB_MODEL_PATH,
    rf_path: str | Path = RF_MODEL_PATH,
    lstm_path: str | Path = LSTM_MODEL_PATH,
    scaler_path: str | Path = LSTM_SCALER_PATH,
    features_path: str | Path = GOLD_FEATURES_PATH,
) -> ModelBundle:
    """Load XGBoost, Random Forest, LSTM + scaler, weights, and province contexts."""
    xgb_p = Path(xgb_path)
    rf_p = Path(rf_path)
    lstm_p = Path(lstm_path)
    scaler_p = Path(scaler_path)
    feat_p = Path(features_path)
    _check_required_files(xgb_p, rf_p, lstm_p, scaler_p, feat_p)

    with xgb_p.open("rb") as f:
        xgb_model = pickle.load(f)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rf_model = joblib.load(rf_p)
        lstm_scaler = joblib.load(scaler_p)

    ckpt = torch.load(lstm_p, map_location="cpu", weights_only=False)
    n_features = int(ckpt.get("n_features", len(LSTM_FEATURES)))
    hidden = int(ckpt.get("hidden", 64))
    layers = int(ckpt.get("layers", 2))
    dropout = float(ckpt.get("dropout", 0.2))
    lstm_features = tuple(ckpt.get("features", LSTM_FEATURES))
    lstm_window = int(ckpt.get("window", 12))
    lstm_target_idx = int(ckpt.get("target_idx", lstm_features.index("spei_3m")))

    lstm_model = LSTMForecaster(
        n_features=n_features,
        hidden=hidden,
        layers=layers,
        dropout=dropout,
    )
    lstm_model.load_state_dict(ckpt["state_dict"])
    lstm_model.eval()

    weights = _load_ensemble_weights()
    province_contexts = _build_province_contexts(feat_p, window=lstm_window)

    return ModelBundle(
        xgb_model=xgb_model,
        rf_model=rf_model,
        lstm_model=lstm_model,
        lstm_scaler=lstm_scaler,
        lstm_features=lstm_features,
        lstm_window=lstm_window,
        lstm_target_idx=lstm_target_idx,
        weights=weights,
        province_contexts=province_contexts,
    )


def get_default_bundle() -> ModelBundle:
    """Return a lazily-loaded process-wide default ModelBundle (non-Streamlit cache)."""
    global _DEFAULT_BUNDLE_CACHE
    if _DEFAULT_BUNDLE_CACHE is None:
        _DEFAULT_BUNDLE_CACHE = load_predictor_bundle()
    return _DEFAULT_BUNDLE_CACHE


def get_province_baseline(
    province: str,
    *,
    bundle: ModelBundle | None = None,
) -> dict[str, Any]:
    """Return the latest baseline inputs and metadata for a canonical Mekong Delta province."""
    norm_prov = normalize_province(province)
    if norm_prov is None:
        raise ValueError(f"Tên tỉnh không thuộc 13 tỉnh chuẩn ĐBSCL: {province!r}")

    active_bundle = bundle if bundle is not None else get_default_bundle()
    ctx = active_bundle.province_contexts.get(norm_prov)
    if ctx is None:
        raise KeyError(f"Không tìm thấy dữ liệu đặc trưng nền cho tỉnh {norm_prov}.")

    row = ctx.latest_row
    return {
        "province": norm_prov,
        "base_month": ctx.base_month,
        "temp_c": round(float(row["temp_mean_celsius"]), 2),
        "precip_mm": round(float(row["precip_monthly_mm"]), 2),
        "soil_surface": round(float(row["soil_moisture_surface"]), 3),
        "soil_root": round(float(row["soil_moisture_rootzone"]), 3),
        "lpa_precip_mm": round(float(ctx.lpa_precip_mm), 2),
        "base_spei3": round(float(row["spei_3m"]), 3),
    }


def _validate_inputs(
    temp_c: float,
    precip_mm: float,
    soil_surface: float,
    soil_root: float,
) -> tuple[float, float, float, float]:
    vals = {
        "temp_c": float(temp_c),
        "precip_mm": float(precip_mm),
        "soil_surface": float(soil_surface),
        "soil_root": float(soil_root),
    }
    for name, val in vals.items():
        if not math.isfinite(val):
            raise ValueError(f"Giá trị đầu vào '{name}' phải là số hữu hạn.")
        low, high = INPUT_BOUNDS[name]
        if not (low <= val <= high):
            raise ValueError(
                f"Giá trị '{name}' ({val}) nằm ngoài phạm vi hợp lệ [{low}, {high}]."
            )
    return vals["temp_c"], vals["precip_mm"], vals["soil_surface"], vals["soil_root"]


def predict_scenario(
    province: str,
    temp_c: float,
    precip_mm: float,
    soil_surface: float,
    soil_root: float,
    *,
    bundle: ModelBundle | None = None,
) -> dict[str, Any]:
    """Run live SPEI-3 scenario inference across XGBoost, RF, LSTM, and Weighted Ensemble.

    Parameters
    ----------
    province:
        Any recognized variant of the 13 Mekong Delta provinces (normalized internally).
    temp_c, precip_mm, soil_surface, soil_root:
        User-controlled climate/hydrology overrides for the latest baseline month.
    bundle:
        Optional pre-loaded ``ModelBundle`` (recommended from ``st.cache_resource`` in UI).

    Notes
    -----
    Features kept unchanged from the province's latest baseline row:
    ``year``, ``latitude``, ``longitude``, ``month_sin``, ``month_cos``,
    ``precip_lag_1m``, ``precip_lag_2m``, ``spei_3m_lag_1m``, ``spei_3m_lag_2m``
    (plus the first 11 historical months of LSTM's 12-month input sequence).
    Derived features recalculated from the 4 inputs: ``water_balance_mm``,
    ``spi_3m``, and ``spei_3m``.
    """
    norm_prov = normalize_province(province)
    if norm_prov is None:
        raise ValueError(f"Tên tỉnh không thuộc 13 tỉnh chuẩn ĐBSCL: {province!r}")

    t_val, p_val, ss_val, sr_val = _validate_inputs(temp_c, precip_mm, soil_surface, soil_root)

    active_bundle = bundle if bundle is not None else get_default_bundle()
    ctx = active_bundle.province_contexts.get(norm_prov)
    if ctx is None:
        raise KeyError(f"Không tìm thấy dữ liệu đặc trưng nền cho tỉnh {norm_prov}.")

    # Build modified feature dict starting from latest province baseline row
    row = dict(ctx.latest_row)
    base_temp = float(row["temp_mean_celsius"])
    base_precip = float(row["precip_monthly_mm"])
    base_wb = float(row["water_balance_mm"])
    base_pet = base_precip - base_wb
    base_spi = float(row["spi_3m"])
    base_spei = float(row["spei_3m"])

    # Override 4 user-controlled inputs
    row["temp_mean_celsius"] = t_val
    row["precip_monthly_mm"] = p_val
    row["soil_moisture_surface"] = ss_val
    row["soil_moisture_rootzone"] = sr_val

    # Recalculate derived features using training-consistent formulas
    new_pet = base_pet + ctx.pet_temp_slope * (t_val - base_temp)
    new_wb = p_val - new_pet
    row["water_balance_mm"] = new_wb
    row["spi_3m"] = base_spi + (p_val - base_precip) / (ctx.std_precip_roll_3m + 1e-6)
    row["spei_3m"] = base_spei + (new_wb - base_wb) / (ctx.std_wb_roll_3m + 1e-6)

    # 1. XGBoost inference
    xgb_df = pd.DataFrame([[row[c] for c in XGB_FEATURES]], columns=list(XGB_FEATURES))
    spei3_xgb = float(active_bundle.xgb_model.predict(xgb_df)[0])

    # 2. Random Forest inference
    rf_df = pd.DataFrame([[row[c] for c in RF_FEATURES]], columns=list(RF_FEATURES))
    spei3_rf = float(active_bundle.rf_model.predict(rf_df)[0])

    # 3. LSTM inference: replace only the last time step of the 12-month sequence, then scale
    seq_df = ctx.history_window[list(active_bundle.lstm_features)].copy()
    for col in active_bundle.lstm_features:
        seq_df.iloc[-1, seq_df.columns.get_loc(col)] = row[col]
    scaled_seq = active_bundle.lstm_scaler.transform(seq_df.to_numpy(dtype=np.float64)).astype(
        np.float32
    )
    with torch.no_grad():
        tensor_x = torch.from_numpy(scaled_seq[np.newaxis, :, :])
        pred_scaled = float(active_bundle.lstm_model(tensor_x).item())

    t_idx = active_bundle.lstm_target_idx
    t_min = float(active_bundle.lstm_scaler.data_min_[t_idx])
    t_scale = float(active_bundle.lstm_scaler.scale_[t_idx])
    spei3_lstm = float(pred_scaled / t_scale + t_min)

    # 4. Weighted Ensemble (exact inverse-validation-MSE weights from upgraded_models_metrics.json)
    w = active_bundle.weights
    spei3_ensemble = float(
        w["xgboost"] * spei3_xgb
        + w["random_forest"] * spei3_rf
        + w["lstm"] * spei3_lstm
    )

    model_preds = (spei3_xgb, spei3_rf, spei3_lstm)
    model_min = float(min(model_preds))
    model_max = float(max(model_preds))

    lpa = ctx.lpa_precip_mm
    lpa_deficit_pct = float(((lpa - p_val) / lpa) * 100.0) if lpa > 0 else 0.0

    severity, color = classify_spei3(spei3_ensemble)
    recommendation = get_agricultural_recommendation(severity, norm_prov)

    return {
        "province": norm_prov,
        "base_month": ctx.base_month,
        "inputs": {
            "temp_c": t_val,
            "precip_mm": p_val,
            "soil_surface": ss_val,
            "soil_root": sr_val,
        },
        "spei3_xgb": spei3_xgb,
        "spei3_rf": spei3_rf,
        "spei3_lstm": spei3_lstm,
        "spei3_ensemble": spei3_ensemble,
        "model_min": model_min,
        "model_max": model_max,
        "model_spread": float(model_max - model_min),
        "lpa_precip_mm": float(lpa),
        "lpa_deficit_pct": lpa_deficit_pct,
        "severity": severity,
        "color": color,
        "recommendation": recommendation,
        "weights": dict(w),
        "fixed_baseline_features": list(BASELINE_FIXED_FEATURES),
    }
