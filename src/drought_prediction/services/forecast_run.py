"""Regional t+1 SPEI-3 forecast runner, forecast_runs persistence, and AI alert generation."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from drought_prediction.analytics.drought_classifier import classify_spei3
from drought_prediction.analytics.recommendations import get_agricultural_recommendation
from drought_prediction.auth.db import get_connection, init_schema
from drought_prediction.auth.permissions import require
from drought_prediction.auth.service import log_action
from drought_prediction.data.forecasts import load_forecasts
from drought_prediction.data.provinces import normalize_province
from drought_prediction.inference.predictor import (
    GOLD_FEATURES_PATH,
    RF_FEATURES,
    XGB_FEATURES,
    ModelBundle,
    get_default_bundle,
)
from drought_prediction.services.alerts import DuplicateActiveAlertError, create_alert

ALERT_SPEI_THRESHOLD = -1.0
_YEAR_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _format_ts(dt: datetime) -> str:
    return _utc_now(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


def _next_year_month(year_month: str) -> str:
    year, month = (int(p) for p in year_month.split("-"))
    if month == 12:
        return f"{year + 1:04d}-01"
    return f"{year:04d}-{month + 1:02d}"


def get_latest_forecast_run_spei(
    province: str,
    target_month: str,
    *,
    db_path: str | Path | None = None,
) -> float | None:
    """Return latest ``spei3_ensemble`` stored in ``forecast_runs`` for ``(province, month)``."""
    norm_prov = normalize_province(province)
    if norm_prov is None:
        return None
    if not isinstance(target_month, str) or not _YEAR_MONTH_RE.match(target_month.strip()):
        return None

    init_schema(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT spei3_ensemble
            FROM forecast_runs
            WHERE province = ? AND target_month = ?
            ORDER BY run_at DESC, id DESC
            LIMIT 1
            """,
            (norm_prov, target_month.strip()),
        ).fetchone()
    return float(row["spei3_ensemble"]) if row is not None else None


def run_next_month(
    actor: dict[str, Any] | None,
    *,
    bundle: ModelBundle | None = None,
    features_path: str | Path | None = None,
    as_of_month: str | None = None,
    alert_threshold: float = ALERT_SPEI_THRESHOLD,
    db_path: str | Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Run 3 models + Weighted Ensemble across all Mekong Delta grid cells for t+1.

    - Reads the latest month (or ``as_of_month``) from ``gold_drought_features.parquet``.
    - Saves all 13 province averages into ``forecast_runs`` with ``target_month = base_month + 1``.
    - For provinces with ``spei3_ensemble < alert_threshold`` (default ``-1.0``):
      auto-creates ``NEW`` (``source='AI'``) alerts via ``services.alerts.create_alert``
      (all provinces for ADMIN; own province only for OFFICER).
    - Skips provinces that already have an active (NEW/IN_REVIEW) alert and returns a
      clear summary message ``"bỏ qua N tỉnh do đã có phiếu"``.
    - Logs 1 ``forecast_run`` audit entry alongside each ``alert_created`` audit entry.
    """
    require(actor, "run_forecast")

    active_bundle = bundle if bundle is not None else get_default_bundle()
    feat_path = Path(features_path) if features_path is not None else GOLD_FEATURES_PATH
    if not feat_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp đặc trưng Gold: {feat_path}")

    gold = pd.read_parquet(feat_path)
    gold["valid_time"] = pd.to_datetime(gold["valid_time"])
    gold["lat_r"] = gold["latitude"].round(1)
    gold["lon_r"] = gold["longitude"].round(1)
    gold["month_sin"] = np.sin(2.0 * np.pi * gold["month"] / 12.0)
    gold["month_cos"] = np.cos(2.0 * np.pi * gold["month"] / 12.0)

    forecasts = load_forecasts()
    cell_prov = forecasts[["lat_r", "lon_r", "province"]].dropna().drop_duplicates()
    merged = gold.merge(cell_prov, on=["lat_r", "lon_r"], how="inner")
    if merged.empty:
        raise ValueError("Không có ô lưới hợp lệ sau khi ánh xạ tỉnh ĐBSCL.")

    if as_of_month is not None:
        if not _YEAR_MONTH_RE.match(as_of_month.strip()):
            raise ValueError(f"Tháng dữ liệu không hợp lệ: {as_of_month!r}")
        base_time = pd.Timestamp(f"{as_of_month.strip()}-01")
        merged = merged.loc[merged["valid_time"] <= base_time].copy()
        if merged.empty or merged["valid_time"].max() != base_time:
            raise ValueError(f"Không tìm thấy dữ liệu tháng {as_of_month} trong Gold parquet.")
    else:
        base_time = merged["valid_time"].max()

    base_month = f"{base_time.year:04d}-{base_time.month:02d}"
    target_month = _next_year_month(base_month)

    last_df = (
        merged.loc[merged["valid_time"] == base_time]
        .sort_values(["lat_r", "lon_r"])
        .reset_index(drop=True)
    )

    # Batch inference: XGBoost & Random Forest
    xgb_pred = active_bundle.xgb_model.predict(last_df[list(XGB_FEATURES)]).astype(np.float64)
    rf_pred = active_bundle.rf_model.predict(last_df[list(RF_FEATURES)]).astype(np.float64)

    # Batch inference: LSTM (window=12 consecutive months ending at base_time per grid cell)
    window = active_bundle.lstm_window
    lstm_feats = list(active_bundle.lstm_features)
    window_start = base_time - pd.DateOffset(months=window - 1)
    hist_slice = (
        merged.loc[merged["valid_time"].between(window_start, base_time)]
        .sort_values(["lat_r", "lon_r", "valid_time"])
    )
    grouped_hist = {
        key: grp[lstm_feats].to_numpy(dtype=np.float64)
        for key, grp in hist_slice.groupby(["lat_r", "lon_r"], sort=False)
    }

    seqs: list[np.ndarray] = []
    valid_lstm_mask: list[bool] = []
    for row_idx, r in last_df.iterrows():
        arr = grouped_hist.get((r["lat_r"], r["lon_r"]))
        if arr is not None and arr.shape[0] == window and not np.isnan(arr).any():
            scaled = active_bundle.lstm_scaler.transform(arr).astype(np.float32)
            seqs.append(scaled)
            valid_lstm_mask.append(True)
        else:
            valid_lstm_mask.append(False)

    lstm_pred = np.full(len(last_df), np.nan, dtype=np.float64)
    if seqs:
        X_lstm = torch.from_numpy(np.stack(seqs))
        with torch.no_grad():
            pred_scaled = active_bundle.lstm_model(X_lstm).numpy().astype(np.float64)
        t_idx = active_bundle.lstm_target_idx
        t_min = float(active_bundle.lstm_scaler.data_min_[t_idx])
        t_scale = float(active_bundle.lstm_scaler.scale_[t_idx])
        lstm_pred[np.asarray(valid_lstm_mask, dtype=bool)] = pred_scaled / t_scale + t_min

    # Weighted Ensemble (fallback to renormalized XGB+RF if any cell missed a full 12-month window)
    w = active_bundle.weights
    ens_pred = np.empty(len(last_df), dtype=np.float64)
    for i in range(len(last_df)):
        if np.isfinite(lstm_pred[i]):
            ens_pred[i] = (
                w["xgboost"] * xgb_pred[i]
                + w["random_forest"] * rf_pred[i]
                + w["lstm"] * lstm_pred[i]
            )
        else:
            denom = w["xgboost"] + w["random_forest"]
            ens_pred[i] = (w["xgboost"] * xgb_pred[i] + w["random_forest"] * rf_pred[i]) / denom

    grid_df = pd.DataFrame(
        {
            "year_month": target_month,
            "province": last_df["province"].to_numpy(),
            "lat_r": last_df["lat_r"].to_numpy(),
            "lon_r": last_df["lon_r"].to_numpy(),
            "spei3_xgb": xgb_pred,
            "spei3_rf": rf_pred,
            "spei3_lstm": lstm_pred,
            "weighted_ensemble": ens_pred,
        }
    )

    # Aggregate to 13 provinces (mean across grid cells)
    prov_rows: list[dict[str, Any]] = []
    for prov, grp in grid_df.groupby("province", sort=True):
        ens_mean = float(grp["weighted_ensemble"].mean())
        severity, color = classify_spei3(ens_mean)
        prov_rows.append(
            {
                "province": prov,
                "target_month": target_month,
                "grid_points": int(len(grp)),
                "spei3_xgb": float(grp["spei3_xgb"].mean()),
                "spei3_rf": float(grp["spei3_rf"].mean()),
                "spei3_lstm": float(grp["spei3_lstm"].mean()),
                "spei3_ensemble": ens_mean,
                "severity": severity,
                "color": color,
                "recommendation": get_agricultural_recommendation(severity, prov),
            }
        )

    province_df = (
        pd.DataFrame(prov_rows)
        .sort_values("spei3_ensemble", ascending=True)
        .reset_index(drop=True)
    )

    run_at = _format_ts(_utc_now(now))
    run_by = str(actor["username"])
    role = actor.get("role")
    officer_province = normalize_province(actor.get("province")) if role == "OFFICER" else None

    # Persist all 13 province forecasts to forecast_runs
    init_schema(db_path)
    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO forecast_runs (run_at, run_by, target_month, province, spei3_ensemble, severity)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run_at,
                    run_by,
                    target_month,
                    r["province"],
                    float(r["spei3_ensemble"]),
                    r["severity"],
                )
                for r in prov_rows
            ],
        )

    # Auto-create NEW (source='AI') alerts for provinces with SPEI-3 < alert_threshold
    drought_rows = province_df.loc[province_df["spei3_ensemble"] < float(alert_threshold)]
    drought_provinces = drought_rows["province"].tolist()

    created_alerts: list[dict[str, Any]] = []
    skipped_provinces: list[str] = []

    for _, row in drought_rows.iterrows():
        prov = str(row["province"])
        if role == "OFFICER" and prov != officer_province:
            continue
        try:
            alert = create_alert(
                actor,
                province=prov,
                month=target_month,
                spei3=float(row["spei3_ensemble"]),
                model="weighted_ensemble",
                source="AI",
                note=f"Tự động sinh từ dự báo t+1 ({target_month})",
                db_path=db_path,
                now=now,
            )
            created_alerts.append(alert)
        except DuplicateActiveAlertError:
            skipped_provinces.append(prov)

    skipped_count = len(skipped_provinces)
    skip_message = (
        f"bỏ qua {skipped_count} tỉnh do đã có phiếu" if skipped_count > 0 else ""
    )

    # Log exactly 1 forecast_run audit entry
    log_action(
        username=run_by,
        role=role,
        action="forecast_run",
        province=officer_province,
        detail=(
            f"base_month:{base_month};target_month:{target_month};"
            f"drought_provinces:{len(drought_provinces)};"
            f"alerts_created:{len(created_alerts)};alerts_skipped:{skipped_count}"
        ),
        db_path=db_path,
        now=now,
    )

    return {
        "base_month": base_month,
        "target_month": target_month,
        "run_at": run_at,
        "run_by": run_by,
        "province_df": province_df,
        "top5_df": province_df.head(5).reset_index(drop=True),
        "grid_df": grid_df,
        "drought_provinces": drought_provinces,
        "created_alerts": created_alerts,
        "skipped_count": skipped_count,
        "skipped_provinces": skipped_provinces,
        "skip_message": skip_message,
    }
