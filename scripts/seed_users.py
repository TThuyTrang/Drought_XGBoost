"""Seed initial user accounts into data/drought_app.db (idempotent, supports --reset)."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
for _path in (str(ROOT_DIR), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from drought_prediction.auth.db import get_connection, init_schema
from drought_prediction.auth.security import hash_password
from drought_prediction.auth.service import log_action, validate_role_province

DEFAULT_DEMO_PASSWORD = "123456"

SEED_ACCOUNTS: tuple[dict[str, Any], ...] = (
    {
        "username": "admin",
        "role": "ADMIN",
        "province": None,
        "full_name": "Quản trị hệ thống",
    },
    {
        "username": "canbo_camau",
        "role": "OFFICER",
        "province": "Cà Mau",
        "full_name": "Cán bộ Thủy lợi Cà Mau",
    },
    {
        "username": "canbo_angiang",
        "role": "OFFICER",
        "province": "An Giang",
        "full_name": "Cán bộ Thủy lợi An Giang",
    },
    {
        "username": "nongdan",
        "role": "VIEWER",
        "province": "Cà Mau",
        "full_name": "Nông dân Cà Mau",
    },
)


def seed_users(
    *,
    reset: bool = False,
    password: str | None = None,
    db_path: str | Path | None = None,
    demo_mode: str | None = None,
) -> dict[str, Any]:
    """Create the 4 default accounts (or reset passwords/locks when ``reset=True``)."""
    resolved_password = (
        password
        if password is not None
        else (os.environ.get("SEED_PASSWORD") or DEFAULT_DEMO_PASSWORD)
    )
    resolved_demo = demo_mode if demo_mode is not None else os.environ.get("DEMO_MODE", "0")

    target_db = init_schema(db_path)
    created: list[str] = []
    reset_list: list[str] = []
    skipped: list[str] = []
    now_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    with get_connection(target_db) as conn:
        for account in SEED_ACCOUNTS:
            username = account["username"]
            role = account["role"]
            norm_province = validate_role_province(role, account["province"])
            full_name = account["full_name"]

            existing = conn.execute(
                "SELECT id, username, role, province FROM users WHERE username = ?",
                (username,),
            ).fetchone()

            if existing is None:
                pw_hash = hash_password(resolved_password)
                conn.execute(
                    """
                    INSERT INTO users (username, password_hash, role, province, full_name, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (username, pw_hash, role, norm_province, full_name, now_ts),
                )
                log_action(
                    username="seed_script",
                    role="ADMIN",
                    action="create_user",
                    province=norm_province,
                    detail=f"seed_user:{username};role:{role}",
                    conn=conn,
                )
                created.append(username)
            elif reset:
                pw_hash = hash_password(resolved_password)
                conn.execute(
                    """
                    UPDATE users
                    SET password_hash = ?, failed_attempts = 0, locked_until = NULL
                    WHERE username = ?
                    """,
                    (pw_hash, username),
                )
                log_action(
                    username="seed_script",
                    role="ADMIN",
                    action="reset_password",
                    province=existing["province"],
                    detail=f"reset_password:{username}",
                    conn=conn,
                )
                reset_list.append(username)
            else:
                skipped.append(username)

    warning_msg = None
    if resolved_password == DEFAULT_DEMO_PASSWORD and str(resolved_demo) != "1":
        warning_msg = (
            "CẢNH BÁO BẢO MẬT: Đang dùng mật khẩu mặc định '123456' khi DEMO_MODE != 1. "
            "Hãy đặt biến môi trường SEED_PASSWORD mạnh hơn cho môi trường thực tế."
        )

    return {
        "db_path": str(target_db),
        "password": resolved_password,
        "created": created,
        "reset": reset_list,
        "skipped": skipped,
        "warning": warning_msg,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed default users for Drought Prediction app.")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Đặt lại mật khẩu, xóa khóa đăng nhập và ghi audit reset_password.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Đường dẫn SQLite tùy chọn (mặc định: data/drought_app.db).",
    )
    args = parser.parse_args(argv)

    result = seed_users(reset=args.reset, db_path=args.db_path)

    print(f"Database: {result['db_path']}")
    print("Danh sách tài khoản seed:")
    for acc in SEED_ACCOUNTS:
        status = (
            "CREATED"
            if acc["username"] in result["created"]
            else ("RESET" if acc["username"] in result["reset"] else "SKIPPED")
        )
        prov_text = acc["province"] or "Toàn vùng (NULL)"
        print(
            f"  - {acc['username']:<14} | role={acc['role']:<7} | "
            f"province={prov_text:<16} | password={result['password']} | {status}"
        )

    if result["warning"]:
        print(f"\n[WARNING] {result['warning']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
