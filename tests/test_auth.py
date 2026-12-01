"""Unit tests for Step 2 authentication, RBAC permissions, audit logs, and seeding."""

from __future__ import annotations

import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
for _p in (str(ROOT_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from drought_prediction.auth.db import get_connection, init_schema
from drought_prediction.auth.permissions import PERMISSIONS, PermissionDenied, can, require
from drought_prediction.auth.security import hash_password, verify_password
from drought_prediction.auth.service import (
    LOCKOUT_MINUTES,
    MAX_FAILED_ATTEMPTS,
    authenticate,
    authenticate_with_message,
    create_user,
    export_csv_bytes,
    get_user_by_username,
    log_action,
    logout,
    record_csv_download,
)
from scripts.seed_users import seed_users


def _audit_count(db_path: Path) -> int:
    with get_connection(db_path) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0])


def test_security_pbkdf2_hashing_and_verification():
    h1 = hash_password("Secret#2026")
    h2 = hash_password("Secret#2026")
    assert h1 != h2  # random salt
    assert "Secret#2026" not in h1
    assert verify_password("Secret#2026", h1) is True
    assert verify_password("WrongPassword", h1) is False
    assert verify_password("Secret#2026", "malformed_hash") is False


def test_schema_idempotent_and_check_constraints(tmp_path):
    db_path = tmp_path / "app.db"
    init_schema(db_path)
    init_schema(db_path)  # idempotent second call

    pw_hash = hash_password("123456")
    ts = "2026-01-01T00:00:00Z"

    with get_connection(db_path) as conn:
        # OFFICER without province must fail CHECK constraint
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO users (username, password_hash, role, province, full_name, created_at)
                VALUES (?, ?, 'OFFICER', NULL, 'No Prov', ?)
                """,
                ("bad_officer_null", pw_hash, ts),
            )

        # OFFICER with non-canonical province must fail CHECK constraint
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO users (username, password_hash, role, province, full_name, created_at)
                VALUES (?, ?, 'OFFICER', 'CàMau', 'Stuck Name', ?)
                """,
                ("bad_officer_concat", pw_hash, ts),
            )

        # VIEWER without province must fail CHECK constraint
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO users (username, password_hash, role, province, full_name, created_at)
                VALUES (?, ?, 'VIEWER', NULL, 'No Prov', ?)
                """,
                ("bad_viewer", pw_hash, ts),
            )

        # ADMIN with province must fail CHECK constraint
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO users (username, password_hash, role, province, full_name, created_at)
                VALUES (?, ?, 'ADMIN', 'Cà Mau', 'Bad Admin', ?)
                """,
                ("bad_admin", pw_hash, ts),
            )


def test_audit_logs_triggers_forbid_update_and_delete(tmp_path):
    db_path = tmp_path / "app.db"
    init_schema(db_path)
    row_id = log_action("admin", "ADMIN", "login_success", detail="test", db_path=db_path)

    with get_connection(db_path) as conn:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE audit_logs SET detail = 'tampered' WHERE id = ?", (row_id,))

        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM audit_logs WHERE id = ?", (row_id,))

    assert _audit_count(db_path) == 1


def test_permissions_matrix_for_all_three_roles(monkeypatch):
    admin = {"username": "admin", "role": "ADMIN", "province": None}
    officer = {"username": "canbo_camau", "role": "OFFICER", "province": "Cà Mau"}
    viewer = {"username": "nongdan", "role": "VIEWER", "province": "Cà Mau"}

    expected = {
        "view_monitor": (True, True, True),
        "view_models": (True, True, False),
        "view_data": (True, True, False),
        "download_data": (True, True, False),
        "view_admin": (True, False, False),
        "manage_users": (True, False, False),
        "view_audit": (True, False, False),
    }

    for perm, (exp_a, exp_o, exp_v) in expected.items():
        assert can(None, perm) is False
        assert can(admin, perm) is exp_a
        assert can(officer, perm) is exp_o
        assert can(viewer, perm) is exp_v

        for user, allowed in ((admin, exp_a), (officer, exp_o), (viewer, exp_v)):
            if allowed:
                require(user, perm)
            else:
                with pytest.raises(PermissionDenied):
                    require(user, perm)

    # Verify own_province scope normalization behavior
    monkeypatch.setitem(
        PERMISSIONS,
        "_test_own_prov",
        {"ADMIN": "all", "OFFICER": "own_province", "VIEWER": "none"},
    )
    assert can(admin, "_test_own_prov", province="An Giang") is True
    assert can(officer, "_test_own_prov", province="Cà Mau") is True
    assert can(officer, "_test_own_prov", province="CàMau") is True
    assert can(officer, "_test_own_prov", province="An Giang") is False
    assert can(viewer, "_test_own_prov", province="Cà Mau") is False


def test_authenticate_success_failure_lockout_and_audit(tmp_path):
    db_path = tmp_path / "app.db"
    seed_users(password="Pass123!", db_path=db_path, demo_mode="1")
    t0 = datetime(2026, 5, 1, 10, 0, 0, tzinfo=timezone.utc)

    before = _audit_count(db_path)
    user = authenticate("canbo_camau", "Pass123!", db_path=db_path, now=t0)
    assert user is not None
    assert user["username"] == "canbo_camau"
    assert user["province"] == "Cà Mau"
    assert "password_hash" not in user
    assert _audit_count(db_path) == before + 1

    # 5 consecutive wrong passwords trigger lockout
    for i in range(1, MAX_FAILED_ATTEMPTS + 1):
        before = _audit_count(db_path)
        res, msg = authenticate_with_message(
            "canbo_camau", "wrong", db_path=db_path, now=t0 + timedelta(seconds=i)
        )
        assert res is None
        assert _audit_count(db_path) == before + 1
        if i == MAX_FAILED_ATTEMPTS:
            assert "khóa" in msg.lower()

    # Correct password during lockout window is still rejected
    before = _audit_count(db_path)
    locked_res, locked_msg = authenticate_with_message(
        "canbo_camau",
        "Pass123!",
        db_path=db_path,
        now=t0 + timedelta(minutes=LOCKOUT_MINUTES - 2),
    )
    assert locked_res is None
    assert "khóa" in locked_msg.lower()
    assert _audit_count(db_path) == before + 1

    # After 5-minute lockout expires, correct password succeeds
    before = _audit_count(db_path)
    unlocked = authenticate(
        "canbo_camau",
        "Pass123!",
        db_path=db_path,
        now=t0 + timedelta(minutes=LOCKOUT_MINUTES + 1),
    )
    assert unlocked is not None
    assert _audit_count(db_path) == before + 1


def test_create_user_requires_permission_validates_province_and_audits(tmp_path):
    db_path = tmp_path / "app.db"
    seed_users(password="123456", db_path=db_path, demo_mode="1")
    admin = get_user_by_username("admin", db_path=db_path)
    officer = get_user_by_username("canbo_camau", db_path=db_path)
    viewer = get_user_by_username("nongdan", db_path=db_path)

    # Non-admin blocked by require('manage_users')
    for non_admin in (officer, viewer, None):
        with pytest.raises(PermissionDenied):
            create_user(
                non_admin,
                username="new_u",
                password="secret",
                role="VIEWER",
                province="Cà Mau",
                db_path=db_path,
            )

    # OFFICER without province rejected at service layer
    with pytest.raises(ValueError, match="tỉnh"):
        create_user(
            admin,
            username="officer_noprov",
            password="secret",
            role="OFFICER",
            province=None,
            db_path=db_path,
        )

    # ADMIN creates OFFICER with concatenated province -> stored as canonical + 1 audit row
    before = _audit_count(db_path)
    created = create_user(
        admin,
        username="canbo_bentre",
        password="secret",
        role="OFFICER",
        province="BếnTre",
        full_name="Cán bộ Bến Tre",
        db_path=db_path,
    )
    assert created["province"] == "Bến Tre"
    assert "password_hash" not in created
    assert _audit_count(db_path) == before + 1


def test_logout_and_download_csv_permissions_and_audit(tmp_path):
    db_path = tmp_path / "app.db"
    seed_users(password="123456", db_path=db_path, demo_mode="1")
    officer = get_user_by_username("canbo_camau", db_path=db_path)
    viewer = get_user_by_username("nongdan", db_path=db_path)

    before = _audit_count(db_path)
    logout(officer, db_path=db_path)
    assert _audit_count(db_path) == before + 1

    # VIEWER blocked from downloading CSV without writing audit
    before = _audit_count(db_path)
    with pytest.raises(PermissionDenied):
        record_csv_download(viewer, dataset_name="test.csv", row_count=10, db_path=db_path)
    assert _audit_count(db_path) == before

    # OFFICER allowed and writes exactly 1 download_csv audit row
    sample_df = pd.DataFrame({"province": ["Cà Mau"], "spei3": [-1.2]})
    before = _audit_count(db_path)
    payload = export_csv_bytes(
        officer, sample_df, dataset_name="camau.csv", province="Cà Mau", db_path=db_path
    )
    assert b"spei3" in payload
    assert _audit_count(db_path) == before + 1
    with get_connection(db_path) as conn:
        last = conn.execute("SELECT action, province FROM audit_logs ORDER BY id DESC LIMIT 1").fetchone()
    assert last["action"] == "download_csv"
    assert last["province"] == "Cà Mau"


def test_seed_users_idempotent_and_reset_flag(tmp_path):
    db_path = tmp_path / "app.db"

    res1 = seed_users(password="123456", db_path=db_path, demo_mode="0")
    assert len(res1["created"]) == 4
    assert res1["warning"] is not None  # warns when password=='123456' and DEMO_MODE!=1

    res2 = seed_users(password="OtherPass!", db_path=db_path, demo_mode="0")
    assert res2["created"] == []
    assert len(res2["skipped"]) == 4
    assert res2["warning"] is None

    with get_connection(db_path) as conn:
        count = int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])
    assert count == 4

    # Original password still works because --reset was not passed
    assert authenticate("admin", "123456", db_path=db_path) is not None

    # Lock nongdan then --reset clears lock, changes password, writes reset_password audit
    for _ in range(MAX_FAILED_ATTEMPTS):
        authenticate("nongdan", "bad", db_path=db_path)
    assert authenticate("nongdan", "123456", db_path=db_path) is None

    res3 = seed_users(reset=True, password="ResetPass#99", db_path=db_path, demo_mode="1")
    assert len(res3["reset"]) == 4
    assert res3["warning"] is None
    assert authenticate("nongdan", "123456", db_path=db_path) is None
    assert authenticate("nongdan", "ResetPass#99", db_path=db_path) is not None

    with get_connection(db_path) as conn:
        reset_audits = int(
            conn.execute("SELECT COUNT(*) FROM audit_logs WHERE action = 'reset_password'").fetchone()[0]
        )
    assert reset_audits == 4
