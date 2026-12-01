"""Unit tests for Step 6 t+1 forecast run, AI alert generation, audit counts, and field report matching."""

from __future__ import annotations

import sys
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
from drought_prediction.data.provinces import STANDARD_PROVINCES
from drought_prediction.inference.predictor import (
    GOLD_FEATURES_PATH,
    LSTM_MODEL_PATH,
    LSTM_SCALER_PATH,
    RF_MODEL_PATH,
    XGB_MODEL_PATH,
    get_default_bundle,
)
from drought_prediction.services.field_reports import (
    field_accuracy,
    spei_to_condition,
    submit_field_report,
)
from drought_prediction.services.forecast_run import (
    get_latest_forecast_run_spei,
    run_next_month,
)
from scripts.seed_users import seed_users


def _require_model_files() -> None:
    missing = [
        p.name
        for p in (
            XGB_MODEL_PATH,
            RF_MODEL_PATH,
            LSTM_MODEL_PATH,
            LSTM_SCALER_PATH,
            GOLD_FEATURES_PATH,
        )
        if not p.is_file()
    ]
    if missing:
        pytest.skip(f"Thiếu tệp model/dữ liệu để chạy test forecast_run: {', '.join(missing)}")


def _table_count(db_path: Path, table: str) -> int:
    with get_connection(db_path) as conn:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


@pytest.fixture(scope="module")
def shared_bundle():
    _require_model_files()
    return get_default_bundle()


@pytest.fixture()
def seeded_env(tmp_path):
    db_path = tmp_path / "forecast_run_test.db"
    seed_users(password="123456", db_path=db_path, demo_mode="1")
    return {
        "db_path": db_path,
        "admin": get_user_by_username("admin", db_path=db_path),
        "canbo_camau": get_user_by_username("canbo_camau", db_path=db_path),
        "nongdan": get_user_by_username("nongdan", db_path=db_path),
    }


def test_run_forecast_permissions_and_nongdan_blocked(seeded_env, shared_bundle):
    db_path = seeded_env["db_path"]
    admin = seeded_env["admin"]
    camau = seeded_env["canbo_camau"]
    nongdan = seeded_env["nongdan"]

    assert can(admin, "run_forecast", province="An Giang") is True
    assert can(camau, "run_forecast", province="Cà Mau") is True
    assert can(camau, "run_forecast", province="An Giang") is False
    assert can(nongdan, "run_forecast", province="Cà Mau") is False

    audits_before = _table_count(db_path, "audit_logs")
    with pytest.raises(PermissionDenied):
        run_next_month(nongdan, bundle=shared_bundle, db_path=db_path)

    assert _table_count(db_path, "forecast_runs") == 0
    assert _table_count(db_path, "alerts") == 0
    assert _table_count(db_path, "audit_logs") == audits_before


def test_admin_run_creates_exact_alerts_for_spei_lt_minus1_and_second_run_skips(
    seeded_env, shared_bundle
):
    db_path = seeded_env["db_path"]
    admin = seeded_env["admin"]

    # Run from peak drought month 2024-03 -> target_month 2024-04 where multiple provinces have SPEI-3 < -1.0
    audits_before = _table_count(db_path, "audit_logs")
    res1 = run_next_month(
        admin, bundle=shared_bundle, as_of_month="2024-03", db_path=db_path
    )

    assert res1["base_month"] == "2024-03"
    assert res1["target_month"] == "2024-04"
    assert set(res1["province_df"]["province"]) == set(STANDARD_PROVINCES)
    assert _table_count(db_path, "forecast_runs") == 13

    n_drought = len(res1["drought_provinces"])
    assert n_drought > 0
    assert len(res1["created_alerts"]) == n_drought
    assert all(a["source"] == "AI" and a["status"] == "NEW" for a in res1["created_alerts"])
    assert res1["skipped_count"] == 0
    assert _table_count(db_path, "alerts") == n_drought
    # Audit count: exactly 1 forecast_run + n_drought alert_created
    assert _table_count(db_path, "audit_logs") == audits_before + 1 + n_drought

    # Second consecutive run creates 0 duplicate alerts and reports skipped count
    audits_before_2 = _table_count(db_path, "audit_logs")
    res2 = run_next_month(
        admin, bundle=shared_bundle, as_of_month="2024-03", db_path=db_path
    )
    assert len(res2["created_alerts"]) == 0
    assert res2["skipped_count"] == n_drought
    assert res2["skip_message"] == f"bỏ qua {n_drought} tỉnh do đã có phiếu"
    assert _table_count(db_path, "alerts") == n_drought
    # Audit count: only +1 forecast_run (0 new alert_created)
    assert _table_count(db_path, "audit_logs") == audits_before_2 + 1


def test_officer_run_only_creates_own_province_alert_but_returns_full_region(
    seeded_env, shared_bundle
):
    db_path = seeded_env["db_path"]
    camau = seeded_env["canbo_camau"]

    audits_before = _table_count(db_path, "audit_logs")
    res1 = run_next_month(
        camau, bundle=shared_bundle, as_of_month="2024-03", db_path=db_path
    )

    # Full region map/table still covers all 13 provinces
    assert len(res1["province_df"]) == 13
    assert "Cà Mau" in res1["drought_provinces"]
    assert len(res1["drought_provinces"]) > 1

    # Only Cà Mau alert is created for canbo_camau
    assert len(res1["created_alerts"]) == 1
    assert res1["created_alerts"][0]["province"] == "Cà Mau"
    assert res1["created_alerts"][0]["source"] == "AI"
    assert _table_count(db_path, "alerts") == 1
    assert _table_count(db_path, "audit_logs") == audits_before + 2  # 1 alert_created + 1 forecast_run

    # Second run skips Cà Mau
    res2 = run_next_month(
        camau, bundle=shared_bundle, as_of_month="2024-03", db_path=db_path
    )
    assert len(res2["created_alerts"]) == 0
    assert res2["skipped_count"] == 1
    assert res2["skip_message"] == "bỏ qua 1 tỉnh do đã có phiếu"
    assert _table_count(db_path, "alerts") == 1


def test_latest_t_plus_1_forecast_run_matches_field_reports_in_2026_01(
    seeded_env, shared_bundle
):
    db_path = seeded_env["db_path"]
    admin = seeded_env["admin"]
    camau = seeded_env["canbo_camau"]

    # Default run uses latest month in gold_drought_features.parquet (2025-12 -> target 2026-01)
    res = run_next_month(admin, bundle=shared_bundle, db_path=db_path)
    assert res["base_month"] == "2025-12"
    assert res["target_month"] == "2026-01"
    assert len(res["province_df"]) == 13
    assert len(res["created_alerts"]) == len(res["drought_provinces"])

    stored_camau_spei = get_latest_forecast_run_spei("Cà Mau", "2026-01", db_path=db_path)
    assert stored_camau_spei is not None
    expected_cond = spei_to_condition(stored_camau_spei)

    # Field report for 2026-01 (NOT in 2022-2025 CSV) must match against forecast_runs!
    rep = submit_field_report(
        camau,
        province="Cà Mau",
        month="2026-01",
        condition=expected_cond,
        note="Đối chiếu với forecast_runs tháng t+1",
        db_path=db_path,
    )
    assert rep["predicted_spei3"] == pytest.approx(stored_camau_spei)
    assert rep["matched"] == 1
    assert rep["match_label"] == "Khớp"

    acc = field_accuracy(admin, db_path=db_path)
    assert acc["evaluated_reports"] == 1
    assert acc["matched_reports"] == 1
    assert acc["accuracy"] == pytest.approx(1.0)
