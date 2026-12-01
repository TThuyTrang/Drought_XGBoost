"""Unit tests for Step 4 field reports, SPEI-3 boundaries, Field Accuracy, RBAC & audit."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
for _p in (str(ROOT_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from drought_prediction.auth.db import get_connection
from drought_prediction.auth.permissions import PermissionDenied, can
from drought_prediction.auth.service import create_user, get_user_by_username
from drought_prediction.data.forecasts import PRIMARY_FORECAST_PATH, province_month_spei
from drought_prediction.services.field_reports import (
    DUPLICATE_REPORT_MSG,
    MAX_NOTE_LENGTH,
    NO_FORECAST_MATCH_LABEL,
    DuplicateFieldReportError,
    condition_band,
    count_severe_field_reports,
    field_accuracy,
    field_accuracy_by_province,
    list_field_reports,
    spei_to_condition,
    submit_field_report,
)
from scripts.seed_users import seed_users


def _audit_count(db_path: Path) -> int:
    with get_connection(db_path) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0])


@pytest.fixture()
def seeded_env(tmp_path):
    db_path = tmp_path / "field_reports_test.db"
    seed_users(password="123456", db_path=db_path, demo_mode="1")
    return {
        "db_path": db_path,
        "admin": get_user_by_username("admin", db_path=db_path),
        "canbo_camau": get_user_by_username("canbo_camau", db_path=db_path),
        "canbo_angiang": get_user_by_username("canbo_angiang", db_path=db_path),
        "nongdan": get_user_by_username("nongdan", db_path=db_path),
    }


def test_condition_band_and_spei_boundaries():
    assert condition_band("Bình thường") == (-0.5, None)
    assert condition_band("Nứt nẻ nhẹ") == (-1.0, -0.5)
    assert condition_band("Thiếu nước tưới") == (-1.5, -1.0)
    assert condition_band("Xâm nhập mặn nặng") == (None, -1.5)

    with pytest.raises(ValueError):
        condition_band("Không hợp lệ")

    # Exact boundary checks: -0.5, -1.0, -1.5 each belong to exactly 1 bucket
    assert spei_to_condition(-0.49) == "Bình thường"
    assert spei_to_condition(-0.5) == "Nứt nẻ nhẹ"
    assert spei_to_condition(-0.75) == "Nứt nẻ nhẹ"
    assert spei_to_condition(-1.0) == "Nứt nẻ nhẹ"
    assert spei_to_condition(-1.0001) == "Thiếu nước tưới"
    assert spei_to_condition(-1.5) == "Thiếu nước tưới"
    assert spei_to_condition(-1.5001) == "Xâm nhập mặn nặng"
    assert spei_to_condition(None) is None


def test_field_report_permissions_matrix(seeded_env):
    admin = seeded_env["admin"]
    camau = seeded_env["canbo_camau"]
    nongdan = seeded_env["nongdan"]

    # submit_field_report
    assert can(admin, "submit_field_report", province="An Giang") is True
    assert can(camau, "submit_field_report", province="Cà Mau") is True
    assert can(camau, "submit_field_report", province="An Giang") is False
    assert can(nongdan, "submit_field_report", province="Cà Mau") is True
    assert can(nongdan, "submit_field_report", province="An Giang") is False

    # view_field_reports
    assert can(admin, "view_field_reports", province="An Giang") is True
    assert can(camau, "view_field_reports", province="Cà Mau") is True
    assert can(camau, "view_field_reports", province="An Giang") is False
    assert can(nongdan, "view_field_reports", owner_username="nongdan") is True
    assert can(nongdan, "view_field_reports", owner_username="canbo_camau") is False

    # view_field_accuracy
    assert can(admin, "view_field_accuracy", province="An Giang") is True
    assert can(camau, "view_field_accuracy", province="Cà Mau") is True
    assert can(camau, "view_field_accuracy", province="An Giang") is False
    assert can(nongdan, "view_field_accuracy", province="Cà Mau") is False


def test_field_accuracy_empty_is_none_and_4_sample_reports_give_two_thirds(seeded_env):
    db_path = seeded_env["db_path"]
    admin = seeded_env["admin"]
    camau = seeded_env["canbo_camau"]
    nongdan = seeded_env["nongdan"]

    # No reports yet -> None
    empty_acc = field_accuracy(admin, db_path=db_path)
    assert empty_acc["accuracy"] is None
    assert empty_acc["evaluated_reports"] == 0

    with pytest.raises(PermissionDenied):
        field_accuracy(nongdan, db_path=db_path)

    # Pick 3 real 2022-2025 months for Cà Mau and check actual forecast conditions
    m1_cond = spei_to_condition(province_month_spei("Cà Mau", "2024-04"))
    m2_cond = spei_to_condition(province_month_spei("Cà Mau", "2024-05"))
    m3_cond = spei_to_condition(province_month_spei("Cà Mau", "2025-12"))
    wrong_cond = "Xâm nhập mặn nặng" if m3_cond != "Xâm nhập mặn nặng" else "Bình thường"

    # 2 matched + 1 mismatched + 1 future month (2026-04 -> matched IS NULL)
    r1 = submit_field_report(camau, province="Cà Mau", month="2024-04", condition=m1_cond, db_path=db_path)
    r2 = submit_field_report(camau, province="Cà Mau", month="2024-05", condition=m2_cond, db_path=db_path)
    r3 = submit_field_report(camau, province="Cà Mau", month="2025-12", condition=wrong_cond, db_path=db_path)
    r4 = submit_field_report(camau, province="Cà Mau", month="2026-04", condition="Thiếu nước tưới", db_path=db_path)

    assert r1["matched"] == 1
    assert r2["matched"] == 1
    assert r3["matched"] == 0
    assert r4["predicted_spei3"] is None
    assert r4["matched"] is None
    assert r4["match_label"] == NO_FORECAST_MATCH_LABEL

    # Field Accuracy MUST be 2/3 (NOT 2/4)!
    acc = field_accuracy(camau, db_path=db_path)
    assert acc["total_reports"] == 4
    assert acc["evaluated_reports"] == 3
    assert acc["matched_reports"] == 2
    assert acc["accuracy"] == pytest.approx(2 / 3)
    assert acc["accuracy"] != pytest.approx(2 / 4)

    by_prov = field_accuracy_by_province(admin, db_path=db_path)
    assert len(by_prov) == 1
    assert by_prov[0]["province"] == "Cà Mau"
    assert by_prov[0]["accuracy"] == pytest.approx(2 / 3)


def test_permissions_duplicate_note_limit_and_audit(seeded_env):
    db_path = seeded_env["db_path"]
    camau = seeded_env["canbo_camau"]
    nongdan = seeded_env["nongdan"]

    before = _audit_count(db_path)

    # nongdan submitting for another province -> PermissionDenied (+0 audit)
    with pytest.raises(PermissionDenied):
        submit_field_report(
            nongdan, province="An Giang", month="2024-04", condition="Bình thường", db_path=db_path
        )
    # officer submitting for another province -> PermissionDenied (+0 audit)
    with pytest.raises(PermissionDenied):
        submit_field_report(
            camau, province="An Giang", month="2024-04", condition="Bình thường", db_path=db_path
        )
    # Note > 500 chars rejected
    with pytest.raises(ValueError, match="500"):
        submit_field_report(
            nongdan,
            province="Cà Mau",
            month="2024-04",
            condition="Bình thường",
            note="x" * (MAX_NOTE_LENGTH + 1),
            db_path=db_path,
        )
    assert _audit_count(db_path) == before

    # Valid submission -> audit +1
    created = submit_field_report(
        nongdan,
        province="CàMau",
        month="2024-04",
        condition="Xâm nhập mặn nặng",
        note="Mặn đo tại cống cao",
        db_path=db_path,
    )
    assert created["province"] == "Cà Mau"
    assert _audit_count(db_path) == before + 1

    # Duplicate (username, province, month) blocked with exact Vietnamese message (+0 audit)
    with pytest.raises(DuplicateFieldReportError, match=DUPLICATE_REPORT_MSG):
        submit_field_report(
            nongdan,
            province="Cà Mau",
            month="2024-04",
            condition="Bình thường",
            db_path=db_path,
        )
    assert _audit_count(db_path) == before + 1


def test_predicted_spei3_saved_in_db_matches_direct_csv_calculation(seeded_env):
    db_path = seeded_env["db_path"]
    camau = seeded_env["canbo_camau"]

    raw_csv = pd.read_csv(PRIMARY_FORECAST_PATH)
    csv_mean = float(
        raw_csv.loc[
            (raw_csv["province"] == "Cà Mau")
            & (raw_csv["year"] == 2024)
            & (raw_csv["month"] == 4),
            "weighted_ensemble",
        ].mean()
    )

    created = submit_field_report(
        camau,
        province="Cà Mau",
        month="2024-04",
        condition="Xâm nhập mặn nặng",
        db_path=db_path,
    )
    with get_connection(db_path) as conn:
        db_val = float(
            conn.execute(
                "SELECT predicted_spei3 FROM field_reports WHERE id = ?",
                (created["id"],),
            ).fetchone()["predicted_spei3"]
        )

    assert db_val == pytest.approx(csv_mean)


def test_visibility_scoping_and_severe_count(seeded_env):
    db_path = seeded_env["db_path"]
    admin = seeded_env["admin"]
    camau = seeded_env["canbo_camau"]
    angiang = seeded_env["canbo_angiang"]
    nongdan = seeded_env["nongdan"]
    nongdan2 = create_user(
        admin,
        username="nongdan_cm2",
        password="123456",
        role="VIEWER",
        province="Cà Mau",
        full_name="Nông dân Cà Mau 2",
        db_path=db_path,
    )

    submit_field_report(nongdan, province="Cà Mau", month="2024-04", condition="Xâm nhập mặn nặng", db_path=db_path)
    submit_field_report(nongdan2, province="Cà Mau", month="2024-04", condition="Thiếu nước tưới", db_path=db_path)
    submit_field_report(camau, province="Cà Mau", month="2024-04", condition="Bình thường", db_path=db_path)
    submit_field_report(angiang, province="An Giang", month="2024-04", condition="Thiếu nước tưới", db_path=db_path)

    # nongdan sees ONLY their own report
    nd_reports = list_field_reports(nongdan, db_path=db_path)
    assert len(nd_reports) == 1
    assert nd_reports[0]["username"] == "nongdan"

    # canbo_camau sees all 3 Cà Mau reports (including nongdan) and NO An Giang reports
    cm_reports = list_field_reports(camau, db_path=db_path)
    assert len(cm_reports) == 3
    assert {r["username"] for r in cm_reports} == {"nongdan", "nongdan_cm2", "canbo_camau"}
    assert count_severe_field_reports(camau, month="2024-04", db_path=db_path) == 2

    # canbo_angiang sees ONLY An Giang report, NOT nongdan's Cà Mau report
    ag_reports = list_field_reports(angiang, db_path=db_path)
    assert len(ag_reports) == 1
    assert ag_reports[0]["username"] == "canbo_angiang"
    assert count_severe_field_reports(angiang, month="2024-04", db_path=db_path) == 1

    # admin sees all 4 reports
    assert len(list_field_reports(admin, db_path=db_path)) == 4
