"""Pure display-data organization helpers for Alerts Kanban, Field Reports, and Models (R1, R6)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from drought_prediction.data.forecasts import PROJECT_ROOT, load_forecasts
from drought_prediction.data.provinces import STANDARD_PROVINCES, normalize_province

GOLD_FEATURES_PATH = PROJECT_ROOT / "data/gold/features/gold_drought_features.parquet"

COASTAL_7_PROVINCES: tuple[str, ...] = (
    "Bạc Liêu",
    "Bến Tre",
    "Cà Mau",
    "Kiên Giang",
    "Sóc Trăng",
    "Tiền Giang",
    "Trà Vinh",
)
INLAND_6_PROVINCES: tuple[str, ...] = (
    "An Giang",
    "Cần Thơ",
    "Đồng Tháp",
    "Hậu Giang",
    "Long An",
    "Vĩnh Long",
)

AREA_FILTER_PROVINCES: dict[str, tuple[str, ...]] = {
    "Toàn ĐBSCL (13 tỉnh)": STANDARD_PROVINCES,
    "7 tỉnh ven biển": COASTAL_7_PROVINCES,
    "6 tỉnh nội địa": INLAND_6_PROVINCES,
}


def group_alerts_by_status(alerts: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group alert dicts into the 3 Kanban buckets: ``NEW``, ``IN_REVIEW``, ``PUBLISHED``."""
    grouped: dict[str, list[dict[str, Any]]] = {
        "NEW": [],
        "IN_REVIEW": [],
        "PUBLISHED": [],
    }
    for alert in alerts or []:
        status = str(alert.get("status") or "").upper()
        if status in grouped:
            grouped[status].append(alert)
    return grouped


def count_field_reports_by_province_month(
    reports: list[dict[str, Any]],
) -> dict[tuple[str, str], int]:
    """Count field reports keyed by ``(canonical_province, 'YYYY-MM')``."""
    counts: dict[tuple[str, str], int] = {}
    for rep in reports or []:
        prov = normalize_province(rep.get("province"))
        month = str(rep.get("month") or "").strip()
        if prov is None or not month:
            continue
        key = (prov, month)
        counts[key] = counts.get(key, 0) + 1
    return counts


def enrich_metrics_with_delta_rmse(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Reorder columns and add ``Delta RMSE`` relative to the lowest-RMSE model."""
    if metrics_df is None or metrics_df.empty:
        return pd.DataFrame(
            columns=["Mô hình", "R²", "RMSE", "MAE", "Bias", "Delta RMSE", "Recall hạn nặng"]
        )

    out = metrics_df.copy()
    rmse_vals = pd.to_numeric(out["RMSE"], errors="coerce")
    if rmse_vals.notna().any():
        best_rmse = float(rmse_vals.min())
        out["Delta RMSE"] = (rmse_vals - best_rmse).round(4)
    else:
        out["Delta RMSE"] = np.nan

    desired_order = [
        c
        for c in ("Mô hình", "R²", "RMSE", "MAE", "Bias", "Delta RMSE", "Recall hạn nặng")
        if c in out.columns
    ]
    return out[desired_order].reset_index(drop=True)


def extract_model_feature_importances(bundle: Any) -> pd.DataFrame:
    """Extract normalized feature importances from XGBoost and Random Forest in ``ModelBundle``."""
    from drought_prediction.inference.predictor import RF_FEATURES, XGB_FEATURES

    label_map = {
        "temp_mean_celsius": "Nhiệt độ TB",
        "precip_monthly_mm": "Lượng mưa tháng",
        "water_balance_mm": "Cân bằng nước",
        "soil_moisture_surface": "Ẩm đất bề mặt",
        "soil_moisture_rootzone": "Ẩm đất tầng rễ",
        "spi_3m": "SPI-3 hiện tại",
        "spei_3m": "SPEI-3 hiện tại",
        "precip_lag_1m": "Mưa trễ 1 tháng",
        "precip_lag_2m": "Mưa trễ 2 tháng",
        "spei_3m_lag_1m": "SPEI-3 trễ 1 tháng",
        "spei_3m_lag_2m": "SPEI-3 trễ 2 tháng",
        "latitude": "Vĩ độ",
        "longitude": "Kinh độ",
        "month_sin": "Chu kỳ tháng (sin)",
        "month_cos": "Chu kỳ tháng (cos)",
        "year": "Năm",
    }

    rows: list[dict[str, Any]] = []
    if bundle is None:
        return pd.DataFrame(columns=["feature", "label", "XGBoost", "Random Forest"])

    xgb_imp: dict[str, float] = {}
    if getattr(bundle, "xgb_model", None) is not None and hasattr(bundle.xgb_model, "feature_importances_"):
        vals = np.asarray(bundle.xgb_model.feature_importances_, dtype=float)
        total = float(vals.sum()) or 1.0
        for feat, v in zip(XGB_FEATURES, vals):
            xgb_imp[feat] = float(v / total * 100.0)

    rf_imp: dict[str, float] = {}
    if getattr(bundle, "rf_model", None) is not None and hasattr(bundle.rf_model, "feature_importances_"):
        vals = np.asarray(bundle.rf_model.feature_importances_, dtype=float)
        total = float(vals.sum()) or 1.0
        for feat, v in zip(RF_FEATURES, vals):
            rf_imp[feat] = float(v / total * 100.0)

    all_feats = list(dict.fromkeys([*XGB_FEATURES, *RF_FEATURES]))
    for feat in all_feats:
        rows.append(
            {
                "feature": feat,
                "label": label_map.get(feat, feat),
                "XGBoost": round(xgb_imp.get(feat, 0.0), 2),
                "Random Forest": round(rf_imp.get(feat, 0.0), 2),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["_avg"] = (df["XGBoost"] + df["Random Forest"]) / 2.0
    return df.sort_values("_avg", ascending=False).drop(columns=["_avg"]).head(10).reset_index(drop=True)


def compute_precip_soil_lag_correlations(
    parquet_path: str | Path | None = None,
    *,
    forecasts_df: pd.DataFrame | None = None,
    province: str | None = None,
) -> pd.DataFrame:
    """Compute lag 0/1/2-month Pearson correlation between rainfall deficit and root-zone soil moisture."""
    cols = ["Độ trễ", "lag_months", "Tương quan (r)"]
    pq_path = Path(parquet_path) if parquet_path is not None else GOLD_FEATURES_PATH
    if not pq_path.is_file():
        return pd.DataFrame(columns=cols)

    try:
        pq = pd.read_parquet(
            pq_path,
            columns=[
                "valid_time",
                "latitude",
                "longitude",
                "precip_monthly_mm",
                "soil_moisture_rootzone",
            ],
        )
        fc = forecasts_df if forecasts_df is not None else load_forecasts()
    except (FileNotFoundError, OSError, ValueError, KeyError):
        return pd.DataFrame(columns=cols)

    if pq.empty or fc.empty:
        return pd.DataFrame(columns=cols)

    cell_map = fc[["lat_r", "lon_r", "province"]].dropna().drop_duplicates()
    pq = pq.copy()
    pq["lat_r"] = pd.to_numeric(pq["latitude"], errors="coerce").round(1)
    pq["lon_r"] = pd.to_numeric(pq["longitude"], errors="coerce").round(1)
    merged = pq.merge(cell_map, on=["lat_r", "lon_r"], how="inner")
    if province and province != "Toàn ĐBSCL":
        norm_p = normalize_province(province)
        if norm_p:
            merged = merged[merged["province"] == norm_p]

    if merged.empty:
        return pd.DataFrame(columns=cols)

    vt = pd.to_datetime(merged["valid_time"], errors="coerce")
    merged["year_month"] = vt.dt.strftime("%Y-%m")
    merged["cal_month"] = vt.dt.month
    merged["precip_monthly_mm"] = pd.to_numeric(merged["precip_monthly_mm"], errors="coerce")
    merged["soil_moisture_rootzone"] = pd.to_numeric(merged["soil_moisture_rootzone"], errors="coerce")
    merged = merged.dropna(subset=["year_month", "cal_month", "precip_monthly_mm", "soil_moisture_rootzone"])

    monthly = (
        merged.groupby(["year_month", "cal_month"], as_index=False)
        .agg({"precip_monthly_mm": "mean", "soil_moisture_rootzone": "mean"})
        .sort_values("year_month")
        .reset_index(drop=True)
    )
    lpa = monthly.groupby("cal_month")["precip_monthly_mm"].transform("mean")
    monthly["precip_deficit"] = (lpa - monthly["precip_monthly_mm"]) / lpa.replace(0, np.nan)

    rows = []
    for lag, label in (
        (0, "Cùng tháng (t)"),
        (1, "Trễ 1 tháng (t-1)"),
        (2, "Trễ 2 tháng (t-2)"),
    ):
        shifted_deficit = monthly["precip_deficit"].shift(lag)
        pair = pd.DataFrame(
            {"deficit": shifted_deficit, "soil": monthly["soil_moisture_rootzone"]}
        ).dropna()
        corr_val = float(pair["deficit"].corr(pair["soil"])) if len(pair) >= 3 else 0.0
        if np.isnan(corr_val):
            corr_val = 0.0
        rows.append({"Độ trễ": label, "lag_months": lag, "Tương quan (r)": round(corr_val, 3)})

    return pd.DataFrame(rows)
