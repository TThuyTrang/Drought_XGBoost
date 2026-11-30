"""Evaluate one-month-ahead XGBoost Basin-Aware v2 forecasts across Mekong Delta regions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from drought_prediction.analytics.recommendations import (
    COASTAL_PROVINCES,
    PROVINCE_DISPLAY_MAP,
    format_province_name,
)
from drought_prediction.models.future_forecaster import (
    BASIN_V2_FEATURES,
    DEFAULT_GOLD_PARQUET,
    DEFAULT_MODELS_DIR,
    load_basin_v2_models,
)

ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = ROOT / "reports/basin_aware_v2"
INLAND_PROVINCES = set(PROVINCE_DISPLAY_MAP.values()) - COASTAL_PROVINCES
TEST_START = pd.Timestamp("2022-01-01")
TEST_END = pd.Timestamp("2025-12-01")
SEVERE_DROUGHT_THRESHOLD = -1.5


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """Compute regression and severe-drought detection metrics."""
    error = predicted - actual
    actual_extreme = actual < SEVERE_DROUGHT_THRESHOLD
    recall = (
        float(np.count_nonzero(actual_extreme & (predicted < SEVERE_DROUGHT_THRESHOLD)))
        / int(actual_extreme.sum())
        if actual_extreme.any()
        else None
    )
    total_sum_squares = float(np.sum((actual - actual.mean()) ** 2))
    return {
        "n": int(len(actual)),
        "MAE": float(np.mean(np.abs(error))),
        "MSE": float(np.mean(error**2)),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "R2": (
            float(1 - np.sum(error**2) / total_sum_squares)
            if total_sum_squares > 0
            else None
        ),
        "Bias": float(np.mean(error)),
        "extreme_drought_threshold": SEVERE_DROUGHT_THRESHOLD,
        "extreme_drought_count": int(actual_extreme.sum()),
        "Extreme_Drought_Recall": recall,
    }


def _evaluate_by_region(frame: pd.DataFrame) -> dict:
    coast = frame["province"].isin(COASTAL_PROVINCES)
    regions = {
        "mekong_delta_all": frame,
        "coastal_7_provinces": frame.loc[coast],
        "inland_6_provinces": frame.loc[~coast],
    }
    result = {}
    for region_name, region in regions.items():
        y_true = region["actual_spei_3m"].to_numpy(dtype=float)
        y_pred = region["predicted_spei_3m"].to_numpy(dtype=float)
        result[region_name] = {
            "n": int(len(region)),
            "models": {
                "XGBoost Basin-Aware v2": compute_metrics(y_true, y_pred),
            },
        }
    return result


def run_evaluation(
    gold_path: Path = DEFAULT_GOLD_PARQUET,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> dict:
    """Run one-month-ahead evaluation for XGBoost Basin-Aware v2 on the 2022-2025 test split."""
    if not Path(gold_path).is_file():
        raise FileNotFoundError(f"Gold Basin-Aware dataset not found: {gold_path}")

    df = pd.read_parquet(gold_path)
    df["valid_time"] = pd.to_datetime(df["valid_time"])
    df = df.sort_values(["latitude", "longitude", "valid_time"]).reset_index(drop=True)
    grouped = df.groupby(["latitude", "longitude"], sort=False)
    df["target_spei_3m"] = grouped["spei_3m"].shift(-1)
    df["target_time"] = grouped["valid_time"].shift(-1)

    next_month = df["valid_time"] + pd.offsets.MonthBegin(1)
    test_df = df.loc[
        df["target_time"].eq(next_month)
        & df["target_time"].between(TEST_START, TEST_END)
    ].dropna(subset=[*BASIN_V2_FEATURES, "target_spei_3m"]).copy()

    if test_df.empty:
        raise ValueError("Test split (2022-01..2025-12) is empty.")

    bundle = load_basin_v2_models(models_dir=models_dir)
    pred_delta = np.asarray(bundle["xgb"].predict(test_df[BASIN_V2_FEATURES]), dtype=np.float64)
    test_df["actual_spei_3m"] = test_df["target_spei_3m"].to_numpy(dtype=np.float64)
    test_df["predicted_spei_3m"] = test_df["spei_3m"].to_numpy(dtype=np.float64) + pred_delta
    test_df["province"] = test_df["province"].map(format_province_name)

    results = _evaluate_by_region(test_df)
    report = {
        "title": "XGBoost Basin-Aware v2 SPEI-3 one-month-ahead evaluation",
        "model": "XGBoost Basin-Aware v2",
        "model_artifact": "models/basin_aware_v2/xgboost_basin_v2.ubj",
        "test_period": "2022-01 through 2025-12",
        "forecast_horizon_months": 1,
        "test_rows": int(len(test_df)),
        "severe_drought_definition": "actual SPEI-3 < -1.5",
        "metrics_by_region": results,
        "province_groups": {
            "coastal_7_provinces": sorted(COASTAL_PROVINCES),
            "inland_6_provinces": sorted(INLAND_PROVINCES),
        },
        "bias_definition": "mean(predicted SPEI-3 - observed SPEI-3)",
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "xgboost_basin_v2_metrics.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"Saved XGBoost Basin-Aware v2 evaluation metrics to {report_path}")
    return report


if __name__ == "__main__":
    run_evaluation()
