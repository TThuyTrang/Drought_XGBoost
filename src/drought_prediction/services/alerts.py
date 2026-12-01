"""Drought alert workflow service (NEW -> IN_REVIEW -> PUBLISHED) with RBAC & audit."""

from __future__ import annotations

import math
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from drought_prediction.analytics.drought_classifier import classify_spei3
from drought_prediction.analytics.recommendations import get_agricultural_recommendation
from drought_prediction.auth.db import get_connection, init_schema
from drought_prediction.auth.permissions import can, require
from drought_prediction.auth.service import log_action
from drought_prediction.data.forecasts import (
    MODEL_COLUMN_ALIASES,
    latest_province_spei,
    province_month_spei,
)
from drought_prediction.data.provinces import normalize_province

ALERT_STATUSES: tuple[str, ...] = ("NEW", "IN_REVIEW", "PUBLISHED")
ALERT_SOURCES: tuple[str, ...] = ("AI", "MANUAL")
NEXT_STATUS: dict[str, str] = {
    "NEW": "IN_REVIEW",
    "IN_REVIEW": "PUBLISHED",
}
AUDIT_ACTION_BY_STATUS: dict[str, str] = {
    "IN_REVIEW": "alert_in_review",
    "PUBLISHED": "alert_published",
}
STATUS_LABELS: dict[str, str] = {
    "NEW": "Mới tạo (NEW)",
    "IN_REVIEW": "Đang rà soát (IN_REVIEW)",
    "PUBLISHED": "Đã phát hành (PUBLISHED)",
}

DUPLICATE_ACTIVE_ALERT_MSG = "Đã có phiếu đang xử lý cho tỉnh này trong tháng này"

_YEAR_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
_FORECAST_MODELS: frozenset[str] = frozenset(
    {
        "weighted_ensemble",
        "xgboost",
        "lstm",
        "random_forest",
        "seasonal_persistence",
        *MODEL_COLUMN_ALIASES.keys(),
    }
)


class DuplicateActiveAlertError(ValueError):
    """Raised when an active (NEW/IN_REVIEW) alert already exists for (province, month)."""


class InvalidAlertTransitionError(ValueError):
    """Raised on backward, skipped, or terminal alert status transitions."""


class AlertNotFoundError(LookupError):
    """Raised when an alert ID does not exist."""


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


def _shift_year_month(year_month: str, delta_months: int) -> str:
    year, month = (int(part) for part in year_month.split("-"))
    total = year * 12 + (month - 1) + delta_months
    new_year, new_month_zero = divmod(total, 12)
    return f"{new_year:04d}-{new_month_zero + 1:02d}"


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "province": row["province"],
        "month": row["month"],
        "spei3": float(row["spei3"]),
        "severity": row["severity"],
        "model": row["model"],
        "status": row["status"],
        "source": row["source"],
        "created_by": row["created_by"],
        "created_at": row["created_at"],
        "updated_by": row["updated_by"],
        "updated_at": row["updated_at"],
        "note": row["note"] or "",
    }


def _resolve_server_spei3(
    province: str,
    month: str,
    model: str,
    provided_spei3: float | None,
) -> float:
    """Recompute SPEI-3 from forecast data when available (R9); fallback to validated value."""
    computed: float | None = None
    if model in _FORECAST_MODELS:
        try:
            computed = province_month_spei(province, month, model=model)
        except (FileNotFoundError, ValueError):
            computed = None

    if computed is not None:
        return float(computed)

    if provided_spei3 is None:
        if model in _FORECAST_MODELS:
            try:
                latest = latest_province_spei(province, model=model)
            except (FileNotFoundError, ValueError):
                latest = None
            if latest is not None:
                return float(latest[1])
        raise ValueError(
            f"Không có dữ liệu dự báo cho {province} tháng {month}; "
            "cần cung cấp giá trị SPEI-3 hợp lệ."
        )
    try:
        val = float(provided_spei3)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Giá trị SPEI-3 không hợp lệ: {provided_spei3!r}") from exc
    if not math.isfinite(val):
        raise ValueError("Giá trị SPEI-3 phải là số hữu hạn.")
    return val


def create_alert(
    actor: dict[str, Any] | None,
    *,
    province: str,
    month: str,
    spei3: float | None = None,
    model: str = "weighted_ensemble",
    source: str = "MANUAL",
    note: str = "",
    db_path: str | Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Create a NEW drought alert with server-side RBAC, SPEI-3/severity calculation & audit."""
    norm_province = normalize_province(province)
    if norm_province is None:
        raise ValueError(f"Tên tỉnh không thuộc 13 tỉnh chuẩn ĐBSCL: {province!r}")

    require(actor, "create_alert", province=norm_province)

    clean_month = _validate_month(month)
    clean_source = (source or "MANUAL").strip().upper()
    if clean_source not in ALERT_SOURCES:
        raise ValueError(f"Nguồn phiếu không hợp lệ: {source!r}. Phải thuộc {ALERT_SOURCES}.")
    clean_model = (model or "weighted_ensemble").strip()
    if not clean_model:
        raise ValueError("Tên mô hình không được để trống.")

    resolved_spei3 = _resolve_server_spei3(norm_province, clean_month, clean_model, spei3)
    severity, _ = classify_spei3(resolved_spei3)

    ts_str = _format_ts(_utc_now(now))
    username = str(actor["username"])
    role = actor.get("role")

    init_schema(db_path)
    try:
        with get_connection(db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO alerts (
                    province, month, spei3, severity, model, status, source,
                    created_by, created_at, updated_by, updated_at, note
                )
                VALUES (?, ?, ?, ?, ?, 'NEW', ?, ?, ?, ?, ?, ?)
                """,
                (
                    norm_province,
                    clean_month,
                    resolved_spei3,
                    severity,
                    clean_model,
                    clean_source,
                    username,
                    ts_str,
                    username,
                    ts_str,
                    (note or "").strip(),
                ),
            )
            new_id = int(cur.lastrowid)
            log_action(
                username=username,
                role=role,
                action="alert_created",
                province=norm_province,
                detail=(
                    f"alert_id:{new_id};month:{clean_month};spei3:{resolved_spei3:.3f};"
                    f"severity:{severity};source:{clean_source}"
                ),
                conn=conn,
                now=now,
            )
            row = conn.execute("SELECT * FROM alerts WHERE id = ?", (new_id,)).fetchone()
    except sqlite3.IntegrityError as exc:
        if "UNIQUE" in str(exc).upper():
            raise DuplicateActiveAlertError(DUPLICATE_ACTIVE_ALERT_MSG) from exc
        raise

    return _row_to_dict(row)


def advance_alert(
    actor: dict[str, Any] | None,
    alert_id: int,
    *,
    target_status: str | None = None,
    note: str | None = None,
    db_path: str | Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Advance an alert strictly along NEW -> IN_REVIEW -> PUBLISHED with RBAC & audit."""
    # General capability gate first (blocks VIEWER/anonymous immediately)
    require(actor, "update_alert")

    init_schema(db_path)
    ts_str = _format_ts(_utc_now(now))
    username = str(actor["username"])
    role = actor.get("role")

    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM alerts WHERE id = ?", (int(alert_id),)).fetchone()
        if row is None:
            raise AlertNotFoundError(f"Không tìm thấy phiếu cảnh báo #{alert_id}.")

        # Province-scoped authorization using the authoritative province stored in DB (R4)
        alert_province = row["province"]
        require(actor, "update_alert", province=alert_province)

        current_status = row["status"]
        expected_next = NEXT_STATUS.get(current_status)
        if expected_next is None:
            raise InvalidAlertTransitionError(
                f"Phiếu #{alert_id} đã ở trạng thái '{current_status}', không thể chuyển tiếp hoặc quay lui."
            )

        if target_status is not None and target_status != expected_next:
            raise InvalidAlertTransitionError(
                f"Không thể chuyển phiếu #{alert_id} từ '{current_status}' sang '{target_status}'. "
                f"Chỉ cho phép chuyển tuần tự '{current_status}' -> '{expected_next}'."
            )

        updated_note = row["note"] if note is None else note.strip()
        conn.execute(
            """
            UPDATE alerts
            SET status = ?, updated_by = ?, updated_at = ?, note = ?
            WHERE id = ?
            """,
            (expected_next, username, ts_str, updated_note, int(alert_id)),
        )
        log_action(
            username=username,
            role=role,
            action=AUDIT_ACTION_BY_STATUS[expected_next],
            province=alert_province,
            detail=f"alert_id:{alert_id};{current_status}->{expected_next};month:{row['month']}",
            conn=conn,
            now=now,
        )
        updated_row = conn.execute("SELECT * FROM alerts WHERE id = ?", (int(alert_id),)).fetchone()

    return _row_to_dict(updated_row)


def list_alerts(
    actor: dict[str, Any] | None,
    *,
    status: str | None = None,
    province: str | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """List alerts scoped to the actor's view_alerts permission (never cached per R8)."""
    require(actor, "view_alerts")

    query = "SELECT * FROM alerts WHERE 1=1"
    params: list[Any] = []

    if actor.get("role") == "OFFICER":
        own_prov = normalize_province(actor.get("province"))
        if province is not None:
            require(actor, "view_alerts", province=province)
        query += " AND province = ?"
        params.append(own_prov)
    elif province is not None:
        norm_prov = normalize_province(province)
        if norm_prov is None:
            return []
        query += " AND province = ?"
        params.append(norm_prov)

    if status is not None and status in ALERT_STATUSES:
        query += " AND status = ?"
        params.append(status)

    query += " ORDER BY updated_at DESC, id DESC"

    init_schema(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_published_alerts(
    *,
    months_window: int = 3,
    reference_month: str | None = None,
    user_province: str | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return latest PUBLISHED alert per province within the 3 most recent months (no cache).

    Never returns NEW or IN_REVIEW alerts. Enriches each item with
    ``recommendation`` and ``published_at``, and puts ``user_province`` first.
    """
    init_schema(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM alerts
            WHERE status = 'PUBLISHED'
            ORDER BY month DESC, updated_at DESC, id DESC
            """
        ).fetchall()

    if not rows:
        return []

    published = [_row_to_dict(r) for r in rows]

    anchor = _validate_month(reference_month) if reference_month is not None else max(
        a["month"] for a in published
    )
    window = max(1, int(months_window))
    min_month = _shift_year_month(anchor, -(window - 1))

    in_window = [a for a in published if min_month <= a["month"] <= anchor]
    if not in_window:
        return []

    # Latest PUBLISHED alert per province (rows already ordered by month DESC, updated_at DESC, id DESC)
    latest_by_province: dict[str, dict[str, Any]] = {}
    for alert in in_window:
        prov = alert["province"]
        if prov not in latest_by_province:
            latest_by_province[prov] = alert

    norm_user_prov = normalize_province(user_province) if user_province else None
    results: list[dict[str, Any]] = []
    for alert in latest_by_province.values():
        enriched = dict(alert)
        enriched["published_at"] = alert["updated_at"]
        enriched["recommendation"] = get_agricultural_recommendation(
            alert["severity"], alert["province"]
        )
        enriched["is_user_province"] = bool(
            norm_user_prov is not None and alert["province"] == norm_user_prov
        )
        results.append(enriched)

    results.sort(
        key=lambda item: (
            0 if item["is_user_province"] else 1,
            item["spei3"],
            item["province"],
        )
    )
    return results
