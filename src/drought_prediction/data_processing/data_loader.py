import json
from pathlib import Path
import numpy as np
import pandas as pd
from drought_prediction.spatial.spatial_mapping import load_mekong_delta_boundaries, assign_provinces_to_grid


def _prepare_pred_df(filepath: str, pred_col_alias: str) -> pd.DataFrame | None:
    path = Path(filepath)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["valid_time"] = pd.to_datetime(df["valid_time"])
    df["year"] = df["valid_time"].dt.year.astype(int)
    df["month"] = df["valid_time"].dt.month.astype(int)
    df["lat_r"] = df["latitude"].round(1)
    df["lon_r"] = df["longitude"].round(1)

    sub = df[["year", "month", "lat_r", "lon_r", "actual_spei_3m", "predicted_spei_3m"]].copy()
    sub = sub.rename(columns={
        "actual_spei_3m": "spei3_actual",
        "predicted_spei_3m": pred_col_alias,
    })
    return sub.drop_duplicates(subset=["year", "month", "lat_r", "lon_r"], keep="first")


def load_and_align_predictions(
    xgb_path: str = "data/gold/drought_forecasting/xgboost_predictions_2022_2025.csv",
    gadm_path: str = "data/silver/boundaries/mekong_delta_13_provinces.geojson",
) -> pd.DataFrame:
    merged = _prepare_pred_df(xgb_path, "spei3_xgb")
    if merged is None or merged.empty:
        return pd.DataFrame()

    boundaries = load_mekong_delta_boundaries(gadm_path=gadm_path)
    grid_provinces = assign_provinces_to_grid(merged, boundaries)
    merged = pd.merge(merged, grid_provinces, on=["lat_r", "lon_r"], how="left")
    merged["province"] = merged["province"].fillna("Chưa xác định")

    merged = merged.rename(columns={"lat_r": "latitude", "lon_r": "longitude"})
    merged["valid_time"] = pd.to_datetime(
        merged["year"].astype(str) + "-" + merged["month"].astype(str).str.zfill(2) + "-01"
    )
    return merged.sort_values(["year", "month", "province", "latitude", "longitude"]).reset_index(drop=True)


def load_gold_features(parquet_path: str = "data/gold/gold_drought_features_basin_aware.parquet") -> pd.DataFrame:
    path = Path(parquet_path)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df["lat_r"] = df["latitude"].round(1)
    df["lon_r"] = df["longitude"].round(1)
    return df


def load_evaluation_metrics(eval_dir: str = "reports/basin_aware_v2") -> pd.DataFrame:
    base = Path(eval_dir)
    records = []
    fpath = base / "training_summary_v2.json"
    if fpath.exists():
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        src = data.get("test_metrics_basin_aware_v2", {}).get("XGBoost", {})
        if src:
            records.append({
                "Model": "XGBoost (Basin-Aware)",
                "RMSE": src.get("RMSE", np.nan),
                "MAE": src.get("MAE", np.nan),
                "R2": src.get("R2", np.nan),
                "Bias": src.get("Bias", np.nan),
            })
    return pd.DataFrame(records)
