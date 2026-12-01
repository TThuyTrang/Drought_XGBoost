"""Field report submission, forecast matching, Field Accuracy, and RBAC listing."""

from __future__ import annotations

import math
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from drought_prediction.auth.db import get_connection, init_schema
from drought_prediction.auth.permissions import require
from drought_prediction.auth.service import log_action
from drought_prediction.data.forecasts import province_month_spei
from drought_prediction.data.provinces import STANDARD_PROVINCES, normalize_province
from drought_prediction.services.forecast_run import get_latest_forecast_run_spei

FIELD_CONDITIONS: tuple[str, ...] = (
    "Bình thường",
    "Nứt nẻ nhẹ",
    "Thiếu nước tưới",
    "Xâm nhập mặn nặng",
)

SEVERE_FIELD_CONDITIONS: frozenset[str] = frozenset(
    {
        "Thiếu nước tưới",
        "Xâm nhập mặn nặng",
    }
)

CONDITION_BANDS: dict[str, tuple[float | None, float | None]] = {
    "Bình thường": (-0.5, None),
    "Nứt nẻ nhẹ": (-1.0, -0.5),
    "Thiếu nước tưới": (-1.5, -1.0),
    "Xâm nhập mặn nặng": (None, -1.5),
}

CONDITION_DESCRIPTIONS: dict[str, str] = {
    "Bình thường": "Bình thường (SPEI-3 > -0.5)",
    "Nứt nẻ nhẹ": "Nứt nẻ nhẹ (SPEI-3 trong [-1.0, -0.5])",
    "Thiếu nước tưới": "Thiếu nước tưới (SPEI-3 trong [-1.5, -1.0))",
    "Xâm nhập mặn nặng": "Xâm nhập mặn nặng (SPEI-3 < -1.5)",
}

MAX_NOTE_LENGTH = 500
DUPLICATE_REPORT_MSG = "Bạn đã gửi báo cáo cho tháng này"
NO_FORECAST_MATCH_LABEL = "Chưa có dự báo để đối chiếu"

_YEAR_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


class DuplicateFieldReportError(ValueError):
    """Raised when the same user submits a second report for the same (province, month)."""


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _format_ts(dt: datetime) -> str:
    return _utc_now(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_month(month: str) -> str:
    if not isinstance(month, str) or not _YEAR_MONTH_RE.match(month.strip()):
        raise ValueError(f"Tháng phải có định dạng 'YYYY-MM' hợp lệ (nhận được: {month!r}).")
    return month.strip()


def condition_band(condition: str) -> tuple[float | None, float | None]:
    """Return ``(spei_band_low, spei_band_high)`` for a canonical field condition."""
    if condition not in CONDITION_BANDS:
        raise ValueError(
            f"Tình trạng thực địa không hợp lệ: {condition!r}. Phải thuộc {FIELD_CONDITIONS}."
        )
    return CONDITION_BANDS[condition]


def spei_to_condition(spei: float | None) -> str | None:
    """Map a SPEI-3 value onto exactly one field condition bucket.

    Boundary partition (mutually exclusive & collectively exhaustive):
    - ``> -0.5`` -> ``"Bình thường"``
    - ``-1.0 <= spei <= -0.5`` -> ``"Nứt nẻ nhẹ"``
    - ``-1.5 <= spei < -1.0`` -> ``"Thiếu nước tưới"``
    - ``< -1.5`` -> ``"Xâm nhập mặn nặng"``
    """
    if spei is None:
        return None
    try:
        val = float(spei)
    except (TypeError, ValueError):
        return None
    if math.isnan(val) or not math.isfinite(val):
        return None

    if val > -0.5:
        return "Bình thường"
    if -1.0 <= val <= -0.5:
        return "Nứt nẻ nhẹ"
    if -1.5 <= val < -1.0:
        return "Thiếu nước tưới"
    return "Xâm nhập mặn nặng"


def _match_label(matched: int | None) -> str:
    if matched is None:
        return NO_FORECAST_MATCH_LABEL
    return "Khớp" if int(matched) == 1 else "Lệch"


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    matched_val = None if row["matched"] is None else int(row["matched"])
    pred_val = None if row["predicted_spei3"] is None else float(row["predicted_spei3"])
    return {
        "id": int(row["id"]),
        "username": row["username"],
        "province": row["province"],
        "month": row["month"],
        "condition": row["condition"],
        "note": row["note"] or "",
        "spei_band_low": row["spei_band_low"],
        "spei_band_high": row["spei_band_high"],
        "predicted_spei3": pred_val,
        "matched": matched_val,
        "match_label": _match_label(matched_val),
        "created_at": row["created_at"],
    }


def submit_field_report(
    actor: dict[str, Any] | None,
    *,
    province: str,
    month: str,
    condition: str,
    note: str = "",
    db_path: str | Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Submit a field report with RBAC enforcement, server-side forecast matching & audit."""
    norm_province = normalize_province(province)
    if norm_province is None:
        raise ValueError(f"Tên tỉnh không thuộc 13 tỉnh chuẩn ĐBSCL: {province!r}")

    require(actor, "submit_field_report", province=norm_province)

    clean_month = _validate_month(month)
    band_low, band_high = condition_band(condition)

    clean_note = (note or "").strip()
    if len(clean_note) > MAX_NOTE_LENGTH:
        raise ValueError(f"Ghi chú không được vượt quá {MAX_NOTE_LENGTH} ký tự.")

    # R9: look up Weighted Ensemble forecast in retrospective CSV, then fallback to forecast_runs
    try:
        predicted_spei3 = province_month_spei(
            norm_province, clean_month, model="weighted_ensemble"
        )
    except (FileNotFoundError, ValueError):
        predicted_spei3 = None

    if predicted_spei3 is None:
        predicted_spei3 = get_latest_forecast_run_spei(
            norm_province, clean_month, db_path=db_path
        )

    if predicted_spei3 is not None:
        matched: int | None = 1 if spei_to_condition(predicted_spei3) == condition else 0
    else:
        matched = None

    username = str(actor["username"])
    role = actor.get("role")
    ts_str = _format_ts(_utc_now(now))

    init_schema(db_path)
    try:
        with get_connection(db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO field_reports (
                    username, province, month, condition, note,
                    spei_band_low, spei_band_high, predicted_spei3, matched, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    username,
                    norm_province,
                    clean_month,
                    condition,
                    clean_note,
                    band_low,
                    band_high,
                    predicted_spei3,
                    matched,
                    ts_str,
                ),
            )
            new_id = int(cur.lastrowid)
            log_action(
                username=username,
                role=role,
                action="field_report_submitted",
                province=norm_province,
                detail=(
                    f"report_id:{new_id};month:{clean_month};condition:{condition};"
                    f"matched:{matched if matched is not None else 'NULL'}"
                ),
                conn=conn,
                now=now,
            )
            row = conn.execute("SELECT * FROM field_reports WHERE id = ?", (new_id,)).fetchone()
    except sqlite3.IntegrityError as exc:
        if "UNIQUE" in str(exc).upper():
            raise DuplicateFieldReportError(DUPLICATE_REPORT_MSG) from exc
        raise

    return _row_to_dict(row)


def list_field_reports(
    actor: dict[str, Any] | None,
    *,
    province: str | None = None,
    month: str | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """List field reports filtered strictly by actor permission (never cached per R8)."""
    require(actor, "view_field_reports")

    role = actor.get("role")
    query = "SELECT * FROM field_reports WHERE 1=1"
    params: list[Any] = []

    if role == "VIEWER":
        query += " AND username = ?"
        params.append(str(actor["username"]))
        if province is not None:
            norm_prov = normalize_province(province)
            if norm_prov is None:
                return []
            query += " AND province = ?"
            params.append(norm_prov)
    elif role == "OFFICER":
        own_prov = normalize_province(actor.get("province"))
        if province is not None:
            require(actor, "view_field_reports", province=province)
        query += " AND province = ?"
        params.append(own_prov)
    elif province is not None:
        norm_prov = normalize_province(province)
        if norm_prov is None:
            return []
        query += " AND province = ?"
        params.append(norm_prov)

    if month is not None:
        query += " AND month = ?"
        params.append(_validate_month(month))

    query += " ORDER BY created_at DESC, id DESC"

    init_schema(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_dict(r) for r in rows]


def field_accuracy(
    actor: dict[str, Any] | None,
    *,
    province: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute Field Accuracy = matched(1) / evaluated(matched IS NOT NULL).

    Returns ``accuracy=None`` when denominator is 0. Never cached (R8).
    """
    require(actor, "view_field_accuracy", province=province)

    target_province: str | None = None
    if actor.get("role") == "OFFICER":
        target_province = normalize_province(actor.get("province"))
    elif province is not None:
        target_province = normalize_province(province)
        if target_province is None:
            return {
                "province": province,
                "total_reports": 0,
                "evaluated_reports": 0,
                "matched_reports": 0,
                "accuracy": None,
            }

    query = """
        SELECT
            COUNT(*) AS total_reports,
            SUM(CASE WHEN matched IS NOT NULL THEN 1 ELSE 0 END) AS evaluated_reports,
            SUM(CASE WHEN matched = 1 THEN 1 ELSE 0 END) AS matched_reports
        FROM field_reports
    """
    params: list[Any] = []
    if target_province is not None:
        query += " WHERE province = ?"
        params.append(target_province)

    init_schema(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(query, params).fetchone()

    total = int(row["total_reports"] or 0)
    evaluated = int(row["evaluated_reports"] or 0)
    matched = int(row["matched_reports"] or 0)
    acc: float | None = (matched / evaluated) if evaluated > 0 else None

    return {
        "province": target_province or "Toàn ĐBSCL",
        "total_reports": total,
        "evaluated_reports": evaluated,
        "matched_reports": matched,
        "accuracy": acc,
    }


def field_accuracy_by_province(
    actor: dict[str, Any] | None,
    *,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return per-province Field Accuracy rows scoped to actor's permission (no cache)."""
    require(actor, "view_field_accuracy")

    if actor.get("role") == "OFFICER":
        own_prov = normalize_province(actor.get("province"))
        return [field_accuracy(actor, province=own_prov, db_path=db_path)]

    init_schema(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                province,
                COUNT(*) AS total_reports,
                SUM(CASE WHEN matched IS NOT NULL THEN 1 ELSE 0 END) AS evaluated_reports,
                SUM(CASE WHEN matched = 1 THEN 1 ELSE 0 END) AS matched_reports
            FROM field_reports
            GROUP BY province
            ORDER BY province
            """
        ).fetchall()

    by_prov = {r["province"]: r for r in rows}
    result: list[dict[str, Any]] = []
    for prov in STANDARD_PROVINCES:
        if prov not in by_prov:
            continue
        r = by_prov[prov]
        total = int(r["total_reports"] or 0)
        evaluated = int(r["evaluated_reports"] or 0)
        matched = int(r["matched_reports"] or 0)
        result.append(
            {
                "province": prov,
                "total_reports": total,
                "evaluated_reports": evaluated,
                "matched_reports": matched,
                "accuracy": (matched / evaluated) if evaluated > 0 else None,
            }
        )
    return result


def count_severe_field_reports(
    actor: dict[str, Any] | None,
    *,
    month: str,
    province: str | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Count 'Thiếu nước tưới' and 'Xâm nhập mặn nặng' reports for a given month."""
    require(actor, "view_field_reports", province=province)
    clean_month = _validate_month(month)

    reports = list_field_reports(actor, province=province, month=clean_month, db_path=db_path)
    return sum(1 for r in reports if r["condition"] in SEVERE_FIELD_CONDITIONS)
