"""Authentication, user management, CSV download authorization, and read-only audit queries."""

from __future__ import annotations

import math
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from drought_prediction.auth.db import get_connection, init_schema
from drought_prediction.auth.permissions import ROLES, require
from drought_prediction.auth.security import hash_password, verify_password
from drought_prediction.data.provinces import normalize_province

MAX_FAILED_ATTEMPTS = 5
LOCKOUT_MINUTES = 5
MIN_PASSWORD_LENGTH = 6


class DuplicateUsernameError(ValueError):
    """Raised when attempting to create a user with an already-existing username."""


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _format_ts(dt: datetime) -> str:
    return _utc_now(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_ts(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except ValueError:
        return None


def sanitize_user(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    """Return a public user dictionary without password_hash (R10)."""
    keys = row.keys() if hasattr(row, "keys") else ()
    is_active = bool(row["is_active"]) if "is_active" in keys else True
    return {
        "id": row["id"],
        "username": row["username"],
        "role": row["role"],
        "province": row["province"],
        "full_name": row["full_name"],
        "created_at": row["created_at"],
        "is_active": is_active,
    }


def validate_role_province(role: str, province: str | None) -> str | None:
    """Validate and normalize role + province rules (R6 + CHECK constraint mirror)."""
    if role not in ROLES:
        raise ValueError(f"Vai trò không hợp lệ: {role!r}. Phải thuộc {ROLES}.")

    if role == "ADMIN":
        if province is not None and str(province).strip() != "":
            raise ValueError("Tài khoản ADMIN không được gắn tỉnh (province phải là NULL).")
        return None

    norm_province = normalize_province(province)
    if norm_province is None:
        raise ValueError(
            f"Vai trò {role} bắt buộc phải có tên tỉnh chuẩn ĐBSCL (nhận được: {province!r})."
        )
    return norm_province


def validate_new_password(password: str) -> None:
    """Ensure new passwords meet minimum length requirement."""
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Mật khẩu phải có tối thiểu {MIN_PASSWORD_LENGTH} ký tự.")


def log_action(
    username: str,
    role: str | None,
    action: str,
    province: str | None = None,
    detail: str = "",
    *,
    db_path: str | Path | None = None,
    conn: sqlite3.Connection | None = None,
    now: datetime | None = None,
) -> int:
    """Append a single immutable record into audit_logs."""
    norm_prov = normalize_province(province) if province is not None else None
    ts_str = _format_ts(_utc_now(now))

    if conn is not None:
        cur = conn.execute(
            """
            INSERT INTO audit_logs (ts, username, role, action, province, detail)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (ts_str, username, role, action, norm_prov, detail),
        )
        return int(cur.lastrowid)

    init_schema(db_path)
    with get_connection(db_path) as local_conn:
        cur = local_conn.execute(
            """
            INSERT INTO audit_logs (ts, username, role, action, province, detail)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (ts_str, username, role, action, norm_prov, detail),
        )
        return int(cur.lastrowid)


def authenticate_with_message(
    username: str,
    password: str,
    *,
    db_path: str | Path | None = None,
    now: datetime | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Authenticate a user with active check, 5-attempt / 5-minute lockout, and audit logging."""
    init_schema(db_path)
    current_time = _utc_now(now)
    clean_username = (username or "").strip()

    if not clean_username or not password:
        log_action(
            clean_username or "<empty>",
            None,
            "login_failed",
            detail="empty_credentials",
            db_path=db_path,
            now=current_time,
        )
        return None, "Vui lòng nhập đầy đủ tên đăng nhập và mật khẩu."

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?",
            (clean_username,),
        ).fetchone()

        if row is None:
            log_action(
                clean_username,
                None,
                "login_failed",
                detail="user_not_found",
                conn=conn,
                now=current_time,
            )
            return None, "Tên đăng nhập hoặc mật khẩu không đúng."

        if "is_active" in row.keys() and int(row["is_active"]) == 0:
            log_action(
                row["username"],
                row["role"],
                "login_failed",
                province=row["province"],
                detail="account_disabled",
                conn=conn,
                now=current_time,
            )
            return None, "Tài khoản đã bị vô hiệu hóa. Vui lòng liên hệ quản trị viên."

        locked_until_dt = _parse_ts(row["locked_until"])
        if locked_until_dt is not None and locked_until_dt > current_time:
            remaining_sec = int((locked_until_dt - current_time).total_seconds())
            remaining_min = max(1, (remaining_sec + 59) // 60)
            log_action(
                row["username"],
                row["role"],
                "login_failed",
                province=row["province"],
                detail=f"account_locked_until:{row['locked_until']}",
                conn=conn,
                now=current_time,
            )
            return (
                None,
                f"Tài khoản đang bị khóa tạm thời do đăng nhập sai nhiều lần. "
                f"Vui lòng thử lại sau khoảng {remaining_min} phút.",
            )

        current_attempts = int(row["failed_attempts"] or 0)
        if locked_until_dt is not None and locked_until_dt <= current_time:
            current_attempts = 0
            conn.execute(
                "UPDATE users SET failed_attempts = 0, locked_until = NULL WHERE id = ?",
                (row["id"],),
            )

        if verify_password(password, row["password_hash"]):
            conn.execute(
                "UPDATE users SET failed_attempts = 0, locked_until = NULL WHERE id = ?",
                (row["id"],),
            )
            log_action(
                row["username"],
                row["role"],
                "login_success",
                province=row["province"],
                detail="Đăng nhập thành công",
                conn=conn,
                now=current_time,
            )
            return sanitize_user(row), "Đăng nhập thành công."

        new_attempts = current_attempts + 1
        if new_attempts >= MAX_FAILED_ATTEMPTS:
            lock_dt = current_time + timedelta(minutes=LOCKOUT_MINUTES)
            lock_str = _format_ts(lock_dt)
            conn.execute(
                "UPDATE users SET failed_attempts = ?, locked_until = ? WHERE id = ?",
                (new_attempts, lock_str, row["id"]),
            )
            log_action(
                row["username"],
                row["role"],
                "login_failed",
                province=row["province"],
                detail=f"wrong_password;attempts:{new_attempts};locked_until:{lock_str}",
                conn=conn,
                now=current_time,
            )
            return (
                None,
                f"Đăng nhập sai {MAX_FAILED_ATTEMPTS} lần liên tiếp. "
                f"Tài khoản đã bị khóa trong {LOCKOUT_MINUTES} phút.",
            )

        conn.execute(
            "UPDATE users SET failed_attempts = ? WHERE id = ?",
            (new_attempts, row["id"]),
        )
        log_action(
            row["username"],
            row["role"],
            "login_failed",
            province=row["province"],
            detail=f"wrong_password;attempts:{new_attempts}",
            conn=conn,
            now=current_time,
        )
        remaining = MAX_FAILED_ATTEMPTS - new_attempts
        return (
            None,
            f"Tên đăng nhập hoặc mật khẩu không đúng (còn {remaining} lần thử trước khi khóa).",
        )


def authenticate(
    username: str,
    password: str,
    *,
    db_path: str | Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any] | None:
    """Authenticate credentials and return sanitized user dict or None."""
    user, _ = authenticate_with_message(username, password, db_path=db_path, now=now)
    return user


def logout(
    user: dict[str, Any] | None,
    *,
    db_path: str | Path | None = None,
    now: datetime | None = None,
) -> None:
    """Record a logout audit entry for an authenticated user."""
    if not user:
        return
    log_action(
        username=str(user.get("username", "<unknown>")),
        role=user.get("role"),
        action="logout",
        province=user.get("province"),
        detail="Đăng xuất",
        db_path=db_path,
        now=now,
    )


def create_user(
    actor: dict[str, Any] | None,
    *,
    username: str,
    password: str,
    role: str,
    province: str | None = None,
    full_name: str = "",
    db_path: str | Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Create a new user (enforces manage_users + password >= 6 + unique username + audit)."""
    require(actor, "manage_users")

    clean_username = (username or "").strip()
    if not clean_username:
        raise ValueError("Tên đăng nhập không được để trống.")
    if " " in clean_username:
        raise ValueError("Tên đăng nhập không được chứa khoảng trắng.")

    validate_new_password(password)
    norm_province = validate_role_province(role, province)
    pw_hash = hash_password(password)
    created_at = _format_ts(_utc_now(now))

    init_schema(db_path)
    try:
        with get_connection(db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO users (
                    username, password_hash, role, province, full_name, created_at, is_active
                )
                VALUES (?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    clean_username,
                    pw_hash,
                    role,
                    norm_province,
                    (full_name or "").strip(),
                    created_at,
                ),
            )
            new_id = int(cur.lastrowid)
            log_action(
                username=str(actor["username"]),
                role=actor.get("role"),
                action="create_user",
                province=norm_province,
                detail=f"target_user:{clean_username};role:{role}",
                conn=conn,
                now=now,
            )
            row = conn.execute("SELECT * FROM users WHERE id = ?", (new_id,)).fetchone()
    except sqlite3.IntegrityError as exc:
        if "UNIQUE" in str(exc).upper():
            raise DuplicateUsernameError(
                f"Tên đăng nhập '{clean_username}' đã tồn tại. Vui lòng chọn tên khác."
            ) from exc
        raise

    return sanitize_user(row)


def list_users(
    actor: dict[str, Any] | None,
    *,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """List all user accounts without password_hash (requires manage_users; no cache)."""
    require(actor, "manage_users")
    init_schema(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, username, role, province, full_name, created_at,
                   failed_attempts, locked_until, is_active
            FROM users
            ORDER BY id ASC
            """
        ).fetchall()

    return [
        {
            "id": int(r["id"]),
            "username": r["username"],
            "role": r["role"],
            "province": r["province"],
            "full_name": r["full_name"],
            "created_at": r["created_at"],
            "failed_attempts": int(r["failed_attempts"] or 0),
            "locked_until": r["locked_until"],
            "is_active": bool(r["is_active"]),
        }
        for r in rows
    ]


def reset_user_password(
    actor: dict[str, Any] | None,
    target_username: str,
    new_password: str,
    *,
    db_path: str | Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Reset a user's password and clear any lockout (requires manage_users + audit)."""
    require(actor, "manage_users")
    validate_new_password(new_password)

    clean_target = (target_username or "").strip()
    if not clean_target:
        raise ValueError("Tên tài khoản cần đặt lại mật khẩu không được để trống.")

    init_schema(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?",
            (clean_target,),
        ).fetchone()
        if row is None:
            raise LookupError(f"Không tìm thấy tài khoản '{clean_target}'.")

        pw_hash = hash_password(new_password)
        conn.execute(
            """
            UPDATE users
            SET password_hash = ?, failed_attempts = 0, locked_until = NULL
            WHERE id = ?
            """,
            (pw_hash, row["id"]),
        )
        log_action(
            username=str(actor["username"]),
            role=actor.get("role"),
            action="reset_password",
            province=row["province"],
            detail=f"target_user:{clean_target}",
            conn=conn,
            now=now,
        )
        updated = conn.execute("SELECT * FROM users WHERE id = ?", (row["id"],)).fetchone()

    return sanitize_user(updated)


def set_user_active(
    actor: dict[str, Any] | None,
    target_username: str,
    *,
    is_active: bool,
    db_path: str | Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Enable or disable a user account (requires manage_users; blocks admin self-disable)."""
    require(actor, "manage_users")

    clean_target = (target_username or "").strip()
    if not clean_target:
        raise ValueError("Tên tài khoản không được để trống.")

    if not is_active and str(actor.get("username", "")).strip() == clean_target:
        raise ValueError("Quản trị viên không thể tự vô hiệu hóa tài khoản của chính mình.")

    init_schema(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?",
            (clean_target,),
        ).fetchone()
        if row is None:
            raise LookupError(f"Không tìm thấy tài khoản '{clean_target}'.")

        conn.execute(
            "UPDATE users SET is_active = ? WHERE id = ?",
            (1 if is_active else 0, row["id"]),
        )
        audit_action = "reactivate_user" if is_active else "deactivate_user"
        log_action(
            username=str(actor["username"]),
            role=actor.get("role"),
            action=audit_action,
            province=row["province"],
            detail=f"target_user:{clean_target}",
            conn=conn,
            now=now,
        )
        updated = conn.execute("SELECT * FROM users WHERE id = ?", (row["id"],)).fetchone()

    return sanitize_user(updated)


def deactivate_user(
    actor: dict[str, Any] | None,
    target_username: str,
    *,
    db_path: str | Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Disable a user account (convenience wrapper over ``set_user_active``)."""
    return set_user_active(actor, target_username, is_active=False, db_path=db_path, now=now)


def query_audit_logs(
    actor: dict[str, Any] | None,
    *,
    username: str | None = None,
    action: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    page: int = 1,
    page_size: int = 20,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Read-only paginated audit log query (requires view_audit; never cached per R8)."""
    require(actor, "view_audit")

    safe_size = max(1, min(200, int(page_size)))
    safe_page = max(1, int(page))

    where_clauses: list[str] = ["1=1"]
    params: list[Any] = []

    if username and username != "Tất cả":
        where_clauses.append("username = ?")
        params.append(username.strip())
    if action and action != "Tất cả":
        where_clauses.append("action = ?")
        params.append(action.strip())
    if date_from:
        where_clauses.append("substr(ts, 1, 10) >= ?")
        params.append(str(date_from)[:10])
    if date_to:
        where_clauses.append("substr(ts, 1, 10) <= ?")
        params.append(str(date_to)[:10])

    where_sql = " AND ".join(where_clauses)

    init_schema(db_path)
    with get_connection(db_path) as conn:
        total = int(
            conn.execute(f"SELECT COUNT(*) FROM audit_logs WHERE {where_sql}", params).fetchone()[0]
        )
        total_pages = max(1, math.ceil(total / safe_size))
        clamped_page = min(safe_page, total_pages)
        offset = (clamped_page - 1) * safe_size

        rows = conn.execute(
            f"""
            SELECT id, ts, username, role, action, province, detail
            FROM audit_logs
            WHERE {where_sql}
            ORDER BY id DESC
            LIMIT ? OFFSET ?
            """,
            [*params, safe_size, offset],
        ).fetchall()

    return {
        "items": [dict(r) for r in rows],
        "total": total,
        "page": clamped_page,
        "page_size": safe_size,
        "total_pages": total_pages,
    }


def list_audit_filter_options(
    actor: dict[str, Any] | None,
    *,
    db_path: str | Path | None = None,
) -> dict[str, list[str]]:
    """Return distinct usernames and actions for read-only audit log filters."""
    require(actor, "view_audit")
    init_schema(db_path)
    with get_connection(db_path) as conn:
        users = [
            r["username"]
            for r in conn.execute(
                "SELECT DISTINCT username FROM audit_logs ORDER BY username ASC"
            ).fetchall()
        ]
        actions = [
            r["action"]
            for r in conn.execute(
                "SELECT DISTINCT action FROM audit_logs ORDER BY action ASC"
            ).fetchall()
        ]
    return {"usernames": users, "actions": actions}


def record_csv_download(
    actor: dict[str, Any] | None,
    *,
    dataset_name: str,
    row_count: int,
    province: str | None = None,
    db_path: str | Path | None = None,
    now: datetime | None = None,
) -> int:
    """Enforce download_data permission and write a download_csv audit log."""
    require(actor, "download_data", province=province)
    return log_action(
        username=str(actor["username"]),
        role=actor.get("role"),
        action="download_csv",
        province=province,
        detail=f"dataset:{dataset_name};rows:{int(row_count)}",
        db_path=db_path,
        now=now,
    )


def export_csv_bytes(
    actor: dict[str, Any] | None,
    df: pd.DataFrame,
    *,
    dataset_name: str,
    province: str | None = None,
    db_path: str | Path | None = None,
    now: datetime | None = None,
) -> bytes:
    """Authorize CSV download, audit it, and return UTF-8-SIG CSV bytes."""
    record_csv_download(
        actor,
        dataset_name=dataset_name,
        row_count=len(df),
        province=province,
        db_path=db_path,
        now=now,
    )
    return df.to_csv(index=False).encode("utf-8-sig")


def get_user_by_username(
    username: str,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Fetch a sanitized user dict by username, or None if not found."""
    init_schema(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    return sanitize_user(row) if row is not None else None
