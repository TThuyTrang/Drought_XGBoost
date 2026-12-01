"""Unit tests for Step 3 drought alert workflow, permissions, constraints, and audit logs."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
for _p in (str(ROOT_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from drought_prediction.auth.db import get_connection
from drought_prediction.auth.permissions import PermissionDenied, can
from drought_prediction.auth.service import get_user_by_username
from drought_prediction.data.forecasts import province_month_spei
from drought_prediction.services.alerts import (
    DUPLICATE_ACTIVE_ALERT_MSG,
    DuplicateActiveAlertError,
    InvalidAlertTransitionError,
    advance_alert,
    create_alert,
    get_published_alerts,
    list_alerts,
)
from scripts.seed_users import seed_users


def _audit_count(db_path: Path) -> int:
    with get_connection(db_path) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0])


def _last_audit(db_path: Path) -> dict:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM audit_logs ORDER BY id DESC LIMIT 1").fetchone()
    return dict(row)


@pytest.fixture()
def seeded_env(tmp_path):
    db_path = tmp_path / "alerts_test.db"
    seed_users(password="123456", db_path=db_path, demo_mode="1")
    return {
        "db_path": db_path,
        "admin": get_user_by_username("admin", db_path=db_path),
        "canbo_camau": get_user_by_username("canbo_camau", db_path=db_path),
        "canbo_angiang": get_user_by_username("canbo_angiang", db_path=db_path),
        "nongdan": get_user_by_username("nongdan", db_path=db_path),
    }


def test_alert_permissions_matrix(seeded_env):
    admin = seeded_env["admin"]
    camau = seeded_env["canbo_camau"]
    nongdan = seeded_env["nongdan"]

    for perm in ("view_alerts", "create_alert", "update_alert"):
        assert can(admin, perm, province="An Giang") is True
        assert can(camau, perm, province="Cà Mau") is True
        assert can(camau, perm, province="CàMau") is True
        assert can(camau, perm, province="An Giang") is False
        assert can(nongdan, perm, province="Cà Mau") is False

    for actor in (admin, camau, nongdan):
        assert can(actor, "view_published_alerts") is True


def test_nongdan_cannot_create_or_advance_or_list_alerts(seeded_env):
    db_path = seeded_env["db_path"]
    admin = seeded_env["admin"]
    nongdan = seeded_env["nongdan"]

    alert = create_alert(admin, province="Cà Mau", month="2024-04", db_path=db_path)
    before = _audit_count(db_path)

    with pytest.raises(PermissionDenied):
        create_alert(nongdan, province="Cà Mau", month="2024-05", db_path=db_path)
    with pytest.raises(PermissionDenied):
        advance_alert(nongdan, alert["id"], db_path=db_path)
    with pytest.raises(PermissionDenied):
        list_alerts(nongdan, db_path=db_path)

    assert _audit_count(db_path) == before


def test_officer_cannot_create_or_advance_other_province_alert(seeded_env):
    db_path = seeded_env["db_path"]
    angiang_officer = seeded_env["canbo_angiang"]
    camau_officer = seeded_env["canbo_camau"]

    ag_alert = create_alert(
        angiang_officer, province="An Giang", month="2024-04", db_path=db_path
    )
    before = _audit_count(db_path)

    with pytest.raises(PermissionDenied):
        create_alert(camau_officer, province="An Giang", month="2024-05", db_path=db_path)
    with pytest.raises(PermissionDenied):
        advance_alert(camau_officer, ag_alert["id"], db_path=db_path)

    # list_alerts for canbo_camau must not leak An Giang alerts
    assert list_alerts(camau_officer, db_path=db_path) == []
    assert _audit_count(db_path) == before


def test_duplicate_active_alert_blocked_until_published(seeded_env):
    db_path = seeded_env["db_path"]
    camau = seeded_env["canbo_camau"]

    before = _audit_count(db_path)
    first = create_alert(camau, province="CàMau", month="2024-04", spei3=99.0, db_path=db_path)
    assert first["province"] == "Cà Mau"
    assert first["status"] == "NEW"
    # R9: server recomputes SPEI-3 from forecast data instead of trusting UI value 99.0
    expected_spei = province_month_spei("Cà Mau", "2024-04", model="weighted_ensemble")
    assert first["spei3"] == pytest.approx(expected_spei)
    assert _audit_count(db_path) == before + 1
    assert _last_audit(db_path)["action"] == "alert_created"

    # Second alert while first is NEW -> blocked with exact message
    before = _audit_count(db_path)
    with pytest.raises(DuplicateActiveAlertError, match=DUPLICATE_ACTIVE_ALERT_MSG):
        create_alert(camau, province="Cà Mau", month="2024-04", db_path=db_path)
    assert _audit_count(db_path) == before

    # Advance to IN_REVIEW -> audit +1
    before = _audit_count(db_path)
    reviewed = advance_alert(camau, first["id"], db_path=db_path)
    assert reviewed["status"] == "IN_REVIEW"
    assert _audit_count(db_path) == before + 1
    assert _last_audit(db_path)["action"] == "alert_in_review"

    # Still blocked while IN_REVIEW
    with pytest.raises(DuplicateActiveAlertError, match=DUPLICATE_ACTIVE_ALERT_MSG):
        create_alert(camau, province="Cà Mau", month="2024-04", db_path=db_path)

    # Advance to PUBLISHED -> audit +1
    before = _audit_count(db_path)
    published = advance_alert(camau, first["id"], db_path=db_path)
    assert published["status"] == "PUBLISHED"
    assert _audit_count(db_path) == before + 1
    assert _last_audit(db_path)["action"] == "alert_published"

    # Now creating another alert for the same (province, month) succeeds!
    before = _audit_count(db_path)
    second = create_alert(camau, province="Cà Mau", month="2024-04", db_path=db_path)
    assert second["id"] != first["id"]
    assert second["status"] == "NEW"
    assert _audit_count(db_path) == before + 1


def test_invalid_transitions_backward_or_skip_rejected(seeded_env):
    db_path = seeded_env["db_path"]
    admin = seeded_env["admin"]

    alert = create_alert(admin, province="Cà Mau", month="2024-04", db_path=db_path)
    before = _audit_count(db_path)

    # Cannot skip NEW -> PUBLISHED
    with pytest.raises(InvalidAlertTransitionError):
        advance_alert(admin, alert["id"], target_status="PUBLISHED", db_path=db_path)
    assert _audit_count(db_path) == before

    # Move NEW -> IN_REVIEW
    advance_alert(admin, alert["id"], target_status="IN_REVIEW", db_path=db_path)

    # Cannot move backwards IN_REVIEW -> NEW
    before = _audit_count(db_path)
    with pytest.raises(InvalidAlertTransitionError):
        advance_alert(admin, alert["id"], target_status="NEW", db_path=db_path)
    assert _audit_count(db_path) == before

    # Move IN_REVIEW -> PUBLISHED
    advance_alert(admin, alert["id"], target_status="PUBLISHED", db_path=db_path)

    # Cannot advance or revert a PUBLISHED alert
    before = _audit_count(db_path)
    with pytest.raises(InvalidAlertTransitionError):
        advance_alert(admin, alert["id"], db_path=db_path)
    with pytest.raises(InvalidAlertTransitionError):
        advance_alert(admin, alert["id"], target_status="IN_REVIEW", db_path=db_path)
    assert _audit_count(db_path) == before


def test_get_published_alerts_only_published_3_month_window_and_user_province_first(seeded_env):
    db_path = seeded_env["db_path"]
    admin = seeded_env["admin"]
    t0 = datetime(2026, 4, 10, 8, 0, 0, tzinfo=timezone.utc)

    # Draft / in-review alerts must NEVER appear in get_published_alerts()
    a_new = create_alert(
        admin, province="Bến Tre", month="2026-04", spei3=-1.6, db_path=db_path, now=t0
    )
    a_rev = create_alert(
        admin, province="Long An", month="2026-04", spei3=-1.4, db_path=db_path, now=t0
    )
    advance_alert(admin, a_rev["id"], db_path=db_path, now=t0)
    assert get_published_alerts(db_path=db_path) == []

    # Old published alert (outside 3-month window once 2026-04 is published)
    old_pub = create_alert(
        admin, province="Đồng Tháp", month="2025-11", spei3=-1.1, db_path=db_path, now=t0
    )
    advance_alert(admin, old_pub["id"], db_path=db_path, now=t0)
    advance_alert(admin, old_pub["id"], db_path=db_path, now=t0)

    # Two published alerts for An Giang (2026-02 and 2026-04) -> keep latest (2026-04)
    ag_older = create_alert(
        admin, province="An Giang", month="2026-02", spei3=-0.9, db_path=db_path, now=t0
    )
    advance_alert(admin, ag_older["id"], db_path=db_path, now=t0)
    advance_alert(admin, ag_older["id"], db_path=db_path, now=t0)

    ag_newer = create_alert(
        admin,
        province="An Giang",
        month="2026-04",
        spei3=-1.8,
        db_path=db_path,
        now=t0 + timedelta(hours=1),
    )
    advance_alert(admin, ag_newer["id"], db_path=db_path, now=t0 + timedelta(hours=1))
    advance_alert(admin, ag_newer["id"], db_path=db_path, now=t0 + timedelta(hours=1))

    # Published alert for Cà Mau (2026-03, inside 3-month window 2026-02..2026-04)
    cm = create_alert(
        admin,
        province="Cà Mau",
        month="2026-03",
        spei3=-1.2,
        db_path=db_path,
        now=t0 + timedelta(hours=2),
    )
    advance_alert(admin, cm["id"], db_path=db_path, now=t0 + timedelta(hours=2))
    advance_alert(admin, cm["id"], db_path=db_path, now=t0 + timedelta(hours=2))

    published = get_published_alerts(user_province="Cà Mau", db_path=db_path)
    provs = [p["province"] for p in published]

    # Never includes NEW (Bến Tre), IN_REVIEW (Long An), or outside 3-month window (Đồng Tháp)
    assert provs == ["Cà Mau", "An Giang"]
    assert all(p["status"] == "PUBLISHED" for p in published)
    assert published[0]["is_user_province"] is True
    assert published[1]["month"] == "2026-04"
    assert published[0]["recommendation"]
    assert a_new["id"] not in {p["id"] for p in published}


def test_create_alert_outside_retro_window_defaults_to_latest_available_spei3(seeded_env):
    from drought_prediction.data.forecasts import latest_province_spei

    db_path = seeded_env["db_path"]
    camau = seeded_env["canbo_camau"]

    latest_ym, latest_val = latest_province_spei("Cà Mau", model="weighted_ensemble")
    assert latest_ym == "2025-12"

    # Creating alert for 2026-04 without providing spei3 automatically uses latest available (2025-12)
    created = create_alert(camau, province="Cà Mau", month="2026-04", spei3=None, db_path=db_path)
    assert created["month"] == "2026-04"
    assert created["spei3"] == pytest.approx(latest_val)
