"""Scenario simulation persistence with RBAC, server-side recomputation (R9), and audit."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from drought_prediction.auth.db import get_connection, init_schema
from drought_prediction.auth.permissions import require
from drought_prediction.auth.service import log_action
from drought_prediction.data.provinces import normalize_province
from drought_prediction.inference.predictor import ModelBundle, predict_scenario


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _format_ts(dt: datetime) -> str:
    return _utc_now(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "username": row["username"],
        "province": row["province"],
        "scenario": row["scenario"],
        "temp_c": float(row["temp_c"]),
        "precip_mm": float(row["precip_mm"]),
        "soil_surface": float(row["soil_surface"]),
        "soil_root": float(row["soil_root"]),
        "spei3_xgb": float(row["spei3_xgb"]),
        "spei3_rf": float(row["spei3_rf"]),
        "spei3_lstm": float(row["spei3_lstm"]),
        "spei3_ensemble": float(row["spei3_ensemble"]),
        "severity": row["severity"],
        "lpa_deficit_pct": float(row["lpa_deficit_pct"]),
        "note": row["note"] or "",
        "created_at": row["created_at"],
    }


def save_scenario(
    actor: dict[str, Any] | None,
    *,
    province: str,
    temp_c: float,
    precip_mm: float,
    soil_surface: float,
    soil_root: float,
    scenario: str = "Tùy chỉnh",
    note: str = "",
    bundle: ModelBundle | None = None,
    db_path: str | Path | None = None,
    now: datetime | None = None,
    **_ignored_client_predictions: Any,
) -> dict[str, Any]:
    """Authorize, recompute predictions on the server (R9), save to simulation_logs & audit.

    Any client-supplied prediction values (e.g. ``spei3_ensemble``, ``severity``) are
    explicitly ignored; the server always recomputes predictions from raw inputs.
    """
    norm_province = normalize_province(province)
    if norm_province is None:
        raise ValueError(f"Tên tỉnh không thuộc 13 tỉnh chuẩn ĐBSCL: {province!r}")

    require(actor, "save_scenario", province=norm_province)

    # R9: Always recompute predictions on the server from the 4 raw inputs
    prediction = predict_scenario(
        norm_province,
        temp_c=temp_c,
        precip_mm=precip_mm,
        soil_surface=soil_surface,
        soil_root=soil_root,
        bundle=bundle,
    )

    clean_scenario = (scenario or "Tùy chỉnh").strip() or "Tùy chỉnh"
    clean_note = (note or "").strip()
    username = str(actor["username"])
    role = actor.get("role")
    ts_str = _format_ts(_utc_now(now))

    init_schema(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO simulation_logs (
                username, province, scenario,
                temp_c, precip_mm, soil_surface, soil_root,
                spei3_xgb, spei3_rf, spei3_lstm, spei3_ensemble,
                severity, lpa_deficit_pct, note, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                username,
                norm_province,
                clean_scenario,
                prediction["inputs"]["temp_c"],
                prediction["inputs"]["precip_mm"],
                prediction["inputs"]["soil_surface"],
                prediction["inputs"]["soil_root"],
                prediction["spei3_xgb"],
                prediction["spei3_rf"],
                prediction["spei3_lstm"],
                prediction["spei3_ensemble"],
                prediction["severity"],
                prediction["lpa_deficit_pct"],
                clean_note,
                ts_str,
            ),
        )
        new_id = int(cur.lastrowid)
        log_action(
            username=username,
            role=role,
            action="scenario_saved",
            province=norm_province,
            detail=(
                f"sim_id:{new_id};scenario:{clean_scenario};"
                f"spei3_ensemble:{prediction['spei3_ensemble']:.3f};"
                f"severity:{prediction['severity']}"
            ),
            conn=conn,
            now=now,
        )
        row = conn.execute("SELECT * FROM simulation_logs WHERE id = ?", (new_id,)).fetchone()

    return _row_to_dict(row)


def list_scenarios(
    actor: dict[str, Any] | None,
    *,
    province: str | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """List saved scenarios filtered strictly by actor permission (never cached per R8)."""
    require(actor, "view_scenarios")

    role = actor.get("role")
    query = "SELECT * FROM simulation_logs WHERE 1=1"
    params: list[Any] = []

    if role == "OFFICER":
        own_prov = normalize_province(actor.get("province"))
        if province is not None:
            require(actor, "view_scenarios", province=province)
        query += " AND province = ?"
        params.append(own_prov)
    elif province is not None:
        norm_prov = normalize_province(province)
        if norm_prov is None:
            return []
        query += " AND province = ?"
        params.append(norm_prov)

    query += " ORDER BY created_at DESC, id DESC"

    init_schema(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_dict(r) for r in rows]
