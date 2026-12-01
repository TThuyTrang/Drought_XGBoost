"""Forecast CSV loading, normalization, evaluation metrics, and province queries."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from drought_prediction.analytics.drought_classifier import classify_spei3
from drought_prediction.analytics.recommendations import get_agricultural_recommendation
from drought_prediction.data.provinces import STANDARD_PROVINCES, normalize_province

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PRIMARY_FORECAST_PATH = (
    PROJECT_ROOT / "data/gold/drought_forecasting/weighted_ensemble_predictions_2022_2025.csv"
)
FALLBACK_FORECAST_PATH = (
    PROJECT_ROOT / "data/gold/drought_forecasting/ensemble_predictions_2022_2025.csv"
)
METRICS_PATH = PROJECT_ROOT / "reports/evaluation/upgraded_models_metrics.json"

MODEL_COLUMN_ALIASES: dict[str, str] = {
    "spei3_weighted_ensemble": "weighted_ensemble",
    "spei3_weighted_pi95_lower": "weighted_ensemble_pi95_lower",
    "spei3_weighted_pi95_upper": "weighted_ensemble_pi95_upper",
    "spei3_xgb": "xgboost",
    "spei3_lstm": "lstm",
    "spei3_rf": "random_forest",
    "spei3_ensemble": "simple_ensemble",
    "spei3_actual": "actual_spei_3m",
}

MODEL_LABELS: dict[str, str] = {
    "weighted_ensemble": "Weighted Ensemble",
    "xgboost": "XGBoost",
    "lstm": "LSTM",
    "random_forest": "Random Forest",
    "seasonal_persistence": "Seasonal Persistence Baseline",
    "actual_spei_3m": "SPEI-3 Thực tế",
}

REGION_LABELS: dict[str, str] = {
    "mekong_delta_all": "Toàn ĐBSCL (13 tỉnh)",
    "coastal_7_provinces": "Vùng ven biển (7 tỉnh)",
    "inland_6_provinces": "Vùng nội địa (6 tỉnh)",
}

SEVERITY_ORDER: tuple[str, ...] = (
    "Bình thường",
    "Hạn nhẹ",
    "Hạn vừa",
    "Hạn nặng đến cực đoan",
)

_YEAR_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")

_NUMERIC_COLUMNS: tuple[str, ...] = (
    "lat_r",
    "lon_r",
    "weighted_ensemble",
    "weighted_ensemble_pi95_lower",
    "weighted_ensemble_pi95_upper",
    "xgboost",
    "lstm",
    "random_forest",
    "seasonal_persistence",
    "simple_ensemble",
    "actual_spei_3m",
)


def normalize_forecasts(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize forecast columns, 'YYYY-MM' month keys, and canonical province names."""
    if df is None or df.empty:
        return pd.DataFrame(
            columns=[
                "year",
                "month",
                "year_month",
                "valid_time",
                "lat_r",
                "lon_r",
                "province",
                "weighted_ensemble",
                "actual_spei_3m",
                "severity",
                "color",
            ]
        )

    out = df.copy()

    rename_map = {
        src: dst
        for src, dst in MODEL_COLUMN_ALIASES.items()
        if src in out.columns and dst not in out.columns
    }
    if rename_map:
        out = out.rename(columns=rename_map)

    if "lat_r" not in out.columns and "latitude" in out.columns:
        out["lat_r"] = pd.to_numeric(out["latitude"], errors="coerce").round(1)
    if "lon_r" not in out.columns and "longitude" in out.columns:
        out["lon_r"] = pd.to_numeric(out["longitude"], errors="coerce").round(1)

    if ("year" not in out.columns or "month" not in out.columns) and "valid_time" in out.columns:
        vt = pd.to_datetime(out["valid_time"], errors="coerce")
        if "year" not in out.columns:
            out["year"] = vt.dt.year
        if "month" not in out.columns:
            out["month"] = vt.dt.month

    if "year" in out.columns and "month" in out.columns:
        out["year"] = pd.to_numeric(out["year"], errors="coerce").astype("Int64")
        out["month"] = pd.to_numeric(out["month"], errors="coerce").astype("Int64")
        valid_ym = out["year"].notna() & out["month"].notna()
        out["year_month"] = pd.NA
        out.loc[valid_ym, "year_month"] = (
            out.loc[valid_ym, "year"].astype(int).astype(str).str.zfill(4)
            + "-"
            + out.loc[valid_ym, "month"].astype(int).astype(str).str.zfill(2)
        )
        out["valid_time"] = pd.to_datetime(out["year_month"] + "-01", errors="coerce")
    elif "year_month" in out.columns:
        out["valid_time"] = pd.to_datetime(out["year_month"].astype(str) + "-01", errors="coerce")
        out["year"] = out["valid_time"].dt.year.astype("Int64")
        out["month"] = out["valid_time"].dt.month.astype("Int64")

    if "province" in out.columns:
        out["province"] = out["province"].map(normalize_province)
    else:
        out["province"] = None

    for col in _NUMERIC_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if "weighted_ensemble" not in out.columns and "simple_ensemble" in out.columns:
        out["weighted_ensemble"] = out["simple_ensemble"]

    if "weighted_ensemble" in out.columns:
        classified = out["weighted_ensemble"].apply(classify_spei3)
        out["severity"] = [item[0] for item in classified]
        out["color"] = [item[1] for item in classified]
    else:
        out["severity"] = "Không có dữ liệu"
        out["color"] = "#9E9E9E"

    sort_cols = [c for c in ("year_month", "province", "lat_r", "lon_r") if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols, kind="mergesort")
    return out.reset_index(drop=True)


def load_forecasts(
    path: str | Path | None = None,
    *,
    primary_path: str | Path | None = None,
    fallback_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load and normalize 2022–2025 forecast CSV.

    Prefers ``weighted_ensemble_predictions_2022_2025.csv`` and falls back to
    ``ensemble_predictions_2022_2025.csv``. Does not apply Streamlit caching so
    unit tests run deterministically.
    """
    if path is not None:
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"Forecast CSV not found: {source}")
    else:
        primary = Path(primary_path) if primary_path is not None else PRIMARY_FORECAST_PATH
        fallback = Path(fallback_path) if fallback_path is not None else FALLBACK_FORECAST_PATH
        if primary.is_file():
            source = primary
        elif fallback.is_file():
            source = fallback
        else:
            raise FileNotFoundError(
                f"Neither primary ({primary}) nor fallback ({fallback}) forecast CSV exists."
            )

    raw = pd.read_csv(source)
    return normalize_forecasts(raw)


def load_metrics(path: str | Path | None = None) -> dict:
    """Load upgraded model evaluation metrics JSON."""
    source = Path(path) if path is not None else METRICS_PATH
    if not source.is_file():
        raise FileNotFoundError(f"Evaluation metrics JSON not found: {source}")
    with source.open("r", encoding="utf-8") as file:
        return json.load(file)


def build_metrics_dataframe(metrics: dict, region: str = "mekong_delta_all") -> pd.DataFrame:
    """Convert metrics JSON for a region into a display-ready DataFrame.

    ``Recall hạn nặng`` is kept as a 0–1 ratio so UI column formatting displays
    it accurately as a percentage.
    """
    regions = metrics.get("metrics_by_region", {})
    region_block = regions.get(region, {})
    models = region_block.get("models", {})
    rows = []
    for model_name, vals in models.items():
        rows.append(
            {
                "Mô hình": model_name,
                "RMSE": vals.get("RMSE"),
                "MAE": vals.get("MAE"),
                "R²": vals.get("R2"),
                "Bias": vals.get("Bias"),
                "Recall hạn nặng": vals.get("Extreme_Drought_Recall"),
            }
        )
    return pd.DataFrame(rows)


def available_models(df: pd.DataFrame) -> list[str]:
    """Return forecast model columns available in ``df`` in display order."""
    ordered = (
        "weighted_ensemble",
        "xgboost",
        "lstm",
        "random_forest",
        "seasonal_persistence",
    )
    return [col for col in ordered if col in df.columns and df[col].notna().any()]


def filter_forecasts(
    df: pd.DataFrame,
    *,
    provinces: list[str] | tuple[str, ...] | None = None,
    start_ym: str | None = None,
    end_ym: str | None = None,
    year_month: str | None = None,
) -> pd.DataFrame:
    """Filter normalized forecasts by canonical province names and 'YYYY-MM' bounds."""
    if df is None or df.empty:
        return df.copy() if df is not None else normalize_forecasts(pd.DataFrame())

    mask = pd.Series(True, index=df.index)
    if provinces is not None:
        norm_provs = {p for p in (normalize_province(x) for x in provinces) if p is not None}
        mask &= df["province"].isin(norm_provs)
    if year_month is not None:
        mask &= df["year_month"] == year_month
    if start_ym is not None:
        mask &= df["year_month"] >= start_ym
    if end_ym is not None:
        mask &= df["year_month"] <= end_ym
    return df.loc[mask].copy()


def province_month_spei(
    province: str,
    year_month: str,
    model: str = "weighted_ensemble",
    *,
    df: pd.DataFrame | None = None,
) -> float | None:
    """Return mean SPEI-3 across all grid points in ``province`` for ``'YYYY-MM'``."""
    norm_prov = normalize_province(province)
    if norm_prov is None:
        return None
    if not isinstance(year_month, str) or not _YEAR_MONTH_RE.match(year_month.strip()):
        return None

    data = normalize_forecasts(df) if df is not None else load_forecasts()
    if data.empty:
        return None

    model_col = MODEL_COLUMN_ALIASES.get(model, model)
    if model_col not in data.columns:
        raise ValueError(f"Model column '{model}' is not present in forecast data.")

    subset = data.loc[
        (data["province"] == norm_prov) & (data["year_month"] == year_month.strip()),
        model_col,
    ]
    values = pd.to_numeric(subset, errors="coerce").dropna()
    if values.empty:
        return None
    return float(values.mean())


def latest_forecast_month(df: pd.DataFrame | None = None) -> str | None:
    """Return the most recent available 'YYYY-MM' in forecast data."""
    data = normalize_forecasts(df) if df is not None else load_forecasts()
    if data.empty or "year_month" not in data.columns:
        return None
    months = data["year_month"].dropna()
    return str(months.max()) if not months.empty else None


def latest_province_spei(
    province: str,
    model: str = "weighted_ensemble",
    *,
    df: pd.DataFrame | None = None,
) -> tuple[str, float] | None:
    """Return ``(latest_year_month, mean_spei3)`` for ``province`` from the latest available data."""
    norm_prov = normalize_province(province)
    if norm_prov is None:
        return None

    data = normalize_forecasts(df) if df is not None else load_forecasts()
    if data.empty:
        return None

    model_col = MODEL_COLUMN_ALIASES.get(model, model)
    if model_col not in data.columns:
        raise ValueError(f"Model column '{model}' is not present in forecast data.")

    prov_df = data.loc[data["province"] == norm_prov, ["year_month", model_col]].copy()
    prov_df[model_col] = pd.to_numeric(prov_df[model_col], errors="coerce")
    prov_df = prov_df.dropna(subset=["year_month", model_col])
    if prov_df.empty:
        return None

    latest_ym = str(prov_df["year_month"].max())
    latest_vals = prov_df.loc[prov_df["year_month"] == latest_ym, model_col]
    return latest_ym, float(latest_vals.mean())


def province_grid_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Return the number of unique grid points per canonical Mekong Delta province."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["province", "grid_points"])

    valid = df.dropna(subset=["province", "lat_r", "lon_r"])
    unique_cells = valid[["province", "lat_r", "lon_r"]].drop_duplicates()
    counts = (
        unique_cells.groupby("province", as_index=False)
        .size()
        .rename(columns={"size": "grid_points"})
    )
    order_map = {prov: idx for idx, prov in enumerate(STANDARD_PROVINCES)}
    counts["_ord"] = counts["province"].map(lambda p: order_map.get(p, 999))
    counts = counts.sort_values(["_ord", "province"]).drop(columns="_ord").reset_index(drop=True)
    return counts


def summarize_provinces(df: pd.DataFrame, model: str = "weighted_ensemble") -> pd.DataFrame:
    """Aggregate forecast SPEI-3 metrics, severity, and recommendation by province."""
    if df is None or df.empty or model not in df.columns:
        return pd.DataFrame(
            columns=[
                "Tỉnh",
                "Số điểm lưới",
                "SPEI-3 TB",
                "SPEI-3 thấp nhất",
                "Mức độ hạn",
                "Màu",
                "Khuyến nghị nông nghiệp",
            ]
        )

    valid = df.dropna(subset=["province", model]).copy()
    if valid.empty:
        return pd.DataFrame(
            columns=[
                "Tỉnh",
                "Số điểm lưới",
                "SPEI-3 TB",
                "SPEI-3 thấp nhất",
                "Mức độ hạn",
                "Màu",
                "Khuyến nghị nông nghiệp",
            ]
        )

    rows = []
    for prov, grp in valid.groupby("province", sort=True):
        grid_n = int(grp[["lat_r", "lon_r"]].drop_duplicates().shape[0])
        avg_val = float(grp[model].mean())
        min_val = float(grp[model].min())
        severity, color = classify_spei3(avg_val)
        rec = get_agricultural_recommendation(severity, prov)
        rows.append(
            {
                "Tỉnh": prov,
                "Số điểm lưới": grid_n,
                "SPEI-3 TB": round(avg_val, 3),
                "SPEI-3 thấp nhất": round(min_val, 3),
                "Mức độ hạn": severity,
                "Màu": color,
                "Khuyến nghị nông nghiệp": rec,
            }
        )

    summary = pd.DataFrame(rows).sort_values("SPEI-3 TB", ascending=True).reset_index(drop=True)
    return summary
