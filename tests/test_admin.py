"""Unit tests for Step 7 admin user management, read-only audit queries, and RBAC."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
for _p in (str(ROOT_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from drought_prediction.auth import db as auth_db
from drought_prediction.auth import service as auth_service
from drought_prediction.auth.db import get_connection
from drought_prediction.auth.permissions import PermissionDenied
from drought_prediction.auth.service import (
    DuplicateUsernameError,
    authenticate,
    authenticate_with_message,
    create_user,
    deactivate_user,
    get_user_by_username,
    list_audit_filter_options,
    list_users,
    query_audit_logs,
    reset_user_password,
    set_user_active,
)
from scripts.seed_users import seed_users


def _audit_count(db_path: Path) -> int:
    with get_connection(db_path) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0])


@pytest.fixture()
def seeded_env(tmp_path):
    db_path = tmp_path / "admin_test.db"
    seed_users(password="123456", db_path=db_path, demo_mode="1")
    return {
        "db_path": db_path,
        "admin": get_user_by_username("admin", db_path=db_path),
        "canbo_camau": get_user_by_username("canbo_camau", db_path=db_path),
        "nongdan": get_user_by_username("nongdan", db_path=db_path),
    }


def test_non_admin_blocked_from_all_admin_operations(seeded_env):
    db_path = seeded_env["db_path"]
    before = _audit_count(db_path)

    for actor in (seeded_env["canbo_camau"], seeded_env["nongdan"], None):
        with pytest.raises(PermissionDenied):
            create_user(
                actor,
                username="u_test",
                password="password123",
                role="VIEWER",
                province="Cà Mau",
                db_path=db_path,
            )
        with pytest.raises(PermissionDenied):
            list_users(actor, db_path=db_path)
        with pytest.raises(PermissionDenied):
            reset_user_password(actor, "nongdan", "newpass123", db_path=db_path)
        with pytest.raises(PermissionDenied):
            deactivate_user(actor, "nongdan", db_path=db_path)
        with pytest.raises(PermissionDenied):
            query_audit_logs(actor, db_path=db_path)
        with pytest.raises(PermissionDenied):
            list_audit_filter_options(actor, db_path=db_path)

    assert _audit_count(db_path) == before


def test_create_user_validation_min_password_duplicate_and_province(seeded_env):
    db_path = seeded_env["db_path"]
    admin = seeded_env["admin"]
    before = _audit_count(db_path)

    # OFFICER missing province -> ValueError
    with pytest.raises(ValueError, match="tỉnh"):
        create_user(
            admin,
            username="officer_no_prov",
            password="password123",
            role="OFFICER",
            province=None,
            db_path=db_path,
        )

    # Password shorter than 6 characters -> ValueError
    with pytest.raises(ValueError, match="6"):
        create_user(
            admin,
            username="short_pw_user",
            password="12345",
            role="OFFICER",
            province="Bến Tre",
            db_path=db_path,
        )

    # Duplicate username -> DuplicateUsernameError with clear message
    with pytest.raises(DuplicateUsernameError, match="đã tồn tại"):
        create_user(
            admin,
            username="canbo_camau",
            password="password123",
            role="OFFICER",
            province="Cà Mau",
            db_path=db_path,
        )

    assert _audit_count(db_path) == before

    # Valid creation -> +1 audit & no password_hash in list_users
    created = create_user(
        admin,
        username="canbo_travinh",
        password="password123",
        role="OFFICER",
        province="TràVinh",
        full_name="Cán bộ Trà Vinh",
        db_path=db_path,
    )
    assert created["province"] == "Trà Vinh"
    assert "password_hash" not in created
    assert _audit_count(db_path) == before + 1

    all_users = list_users(admin, db_path=db_path)
    assert len(all_users) == 5
    assert all("password_hash" not in u for u in all_users)


def test_reset_password_and_deactivate_reactivate_and_block_self_disable(seeded_env):
    db_path = seeded_env["db_path"]
    admin = seeded_env["admin"]

    # Password < 6 chars rejected on reset
    before = _audit_count(db_path)
    with pytest.raises(ValueError, match="6"):
        reset_user_password(admin, "nongdan", "123", db_path=db_path)
    assert _audit_count(db_path) == before

    # Valid reset -> +1 audit, new password works, old fails
    reset_user_password(admin, "nongdan", "NewPass#2026", db_path=db_path)
    assert _audit_count(db_path) == before + 1
    assert authenticate("nongdan", "123456", db_path=db_path) is None
    assert authenticate("nongdan", "NewPass#2026", db_path=db_path) is not None

    # Admin cannot deactivate themselves -> ValueError (+0 audit)
    before = _audit_count(db_path)
    with pytest.raises(ValueError, match="chính mình"):
        deactivate_user(admin, "admin", db_path=db_path)
    assert _audit_count(db_path) == before

    # Admin deactivates nongdan -> +1 audit, login rejected with disabled message
    disabled = deactivate_user(admin, "nongdan", db_path=db_path)
    assert disabled["is_active"] is False
    assert _audit_count(db_path) == before + 1

    res, msg = authenticate_with_message("nongdan", "NewPass#2026", db_path=db_path)
    assert res is None
    assert "vô hiệu hóa" in msg.lower()

    # Admin reactivates nongdan -> +1 audit, login works again
    before = _audit_count(db_path)
    enabled = set_user_active(admin, "nongdan", is_active=True, db_path=db_path)
    assert enabled["is_active"] is True
    assert _audit_count(db_path) == before + 1
    assert authenticate("nongdan", "NewPass#2026", db_path=db_path) is not None


def test_audit_log_filters_pagination_and_no_modify_or_delete_functions(seeded_env):
    db_path = seeded_env["db_path"]
    admin = seeded_env["admin"]

    # Generate several audit entries
    for i in range(5):
        authenticate("admin", "123456", db_path=db_path)
        reset_user_password(admin, "nongdan", f"Pass#{i:02d}26", db_path=db_path)

    page1 = query_audit_logs(admin, page=1, page_size=5, db_path=db_path)
    page2 = query_audit_logs(admin, page=2, page_size=5, db_path=db_path)
    assert page1["total"] >= 14
    assert len(page1["items"]) == 5
    assert len(page2["items"]) == 5
    assert page1["items"][0]["id"] > page2["items"][0]["id"]

    filtered = query_audit_logs(
        admin, username="admin", action="reset_password", page=1, page_size=20, db_path=db_path
    )
    assert filtered["total"] == 5
    assert all(r["action"] == "reset_password" and r["username"] == "admin" for r in filtered["items"])

    # Verify NO function in auth.service or auth.db updates or deletes audit_logs
    for module in (auth_service, auth_db):
        for name, _ in inspect.getmembers(module, inspect.isfunction):
            low = name.lower()
            assert not (("delete" in low or "update" in low or "edit" in low or "clear" in low) and "audit" in low)
