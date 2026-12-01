"""Unit tests for Step 5 live predictor (XGB/RF/LSTM/Ensemble), SSP, RBAC, and scenarios."""

from __future__ import annotations

import ast
import math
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
from drought_prediction.inference.predictor import (
    GOLD_FEATURES_PATH,
    LSTM_MODEL_PATH,
    LSTM_SCALER_PATH,
    RF_MODEL_PATH,
    XGB_MODEL_PATH,
    apply_ssp,
    get_default_bundle,
    get_province_baseline,
    load_predictor_bundle,
    predict_scenario,
)
from drought_prediction.services.scenarios import list_scenarios, save_scenario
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
        pytest.skip(f"Thiếu tệp model/dữ liệu để chạy test suy luận: {', '.join(missing)}")


def _table_count(db_path: Path, table: str) -> int:
    with get_connection(db_path) as conn:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


@pytest.fixture(scope="module")
def shared_bundle():
    _require_model_files()
    return get_default_bundle()


@pytest.fixture()
def seeded_env(tmp_path):
    db_path = tmp_path / "scenarios_test.db"
    seed_users(password="123456", db_path=db_path, demo_mode="1")
    return {
        "db_path": db_path,
        "admin": get_user_by_username("admin", db_path=db_path),
        "canbo_camau": get_user_by_username("canbo_camau", db_path=db_path),
        "canbo_angiang": get_user_by_username("canbo_angiang", db_path=db_path),
        "nongdan": get_user_by_username("nongdan", db_path=db_path),
    }


def test_predictor_module_never_imports_streamlit():
    src = (ROOT_DIR / "src/drought_prediction/inference/predictor.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("streamlit")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("streamlit")


def test_load_predictor_bundle_raises_when_model_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_predictor_bundle(xgb_path=tmp_path / "missing.pkl")


def test_apply_ssp_exact_three_presets():
    t1, p1 = apply_ssp("SSP1-2.6", 27.0, 100.0)
    assert t1 == pytest.approx(27.5)
    assert p1 == pytest.approx(98.0)

    t2, p2 = apply_ssp("SSP2-4.5", 27.0, 100.0)
    assert t2 == pytest.approx(28.1)
    assert p2 == pytest.approx(90.0)

    t3, p3 = apply_ssp("SSP5-8.5", 27.0, 100.0)
    assert t3 == pytest.approx(28.8)
    assert p3 == pytest.approx(80.0)

    with pytest.raises(ValueError):
        apply_ssp("SSP9-9.9", 27.0, 100.0)


def test_predict_scenario_all_four_models_finite_and_weights_consistent(shared_bundle):
    base = get_province_baseline("Cà Mau", bundle=shared_bundle)
    res = predict_scenario(
        "CàMau",  # also verifies province normalization
        temp_c=base["temp_c"],
        precip_mm=base["precip_mm"],
        soil_surface=base["soil_surface"],
        soil_root=base["soil_root"],
        bundle=shared_bundle,
    )

    assert res["province"] == "Cà Mau"
    for key in ("spei3_xgb", "spei3_rf", "spei3_lstm", "spei3_ensemble", "lpa_deficit_pct"):
        assert math.isfinite(res[key]), f"{key} is not finite: {res[key]}"

    w = res["weights"]
    expected_ens = (
        w["xgboost"] * res["spei3_xgb"]
        + w["random_forest"] * res["spei3_rf"]
        + w["lstm"] * res["spei3_lstm"]
    )
    assert res["spei3_ensemble"] == pytest.approx(expected_ens)
    assert res["model_min"] <= res["model_max"]
    assert res["recommendation"]


def test_ssp585_does_not_increase_ensemble_spei3(shared_bundle):
    for prov in ("Cà Mau", "An Giang", "Bến Tre"):
        base = get_province_baseline(prov, bundle=shared_bundle)
        base_res = predict_scenario(
            prov,
            base["temp_c"],
            base["precip_mm"],
            base["soil_surface"],
            base["soil_root"],
            bundle=shared_bundle,
        )
        t_ssp, p_ssp = apply_ssp("SSP5-8.5", base["temp_c"], base["precip_mm"])
        ssp_res = predict_scenario(
            prov,
            t_ssp,
            p_ssp,
            base["soil_surface"],
            base["soil_root"],
            bundle=shared_bundle,
        )
        assert ssp_res["spei3_ensemble"] <= base_res["spei3_ensemble"]


def test_changing_each_input_individually_changes_model_output(shared_bundle):
    base = get_province_baseline("Cà Mau", bundle=shared_bundle)
    base_res = predict_scenario(
        "Cà Mau",
        base["temp_c"],
        base["precip_mm"],
        base["soil_surface"],
        base["soil_root"],
        bundle=shared_bundle,
    )

    perturbations = {
        "temp_c": (base["temp_c"] + 3.5, base["precip_mm"], base["soil_surface"], base["soil_root"]),
        "precip_mm": (base["temp_c"], max(0.0, base["precip_mm"] * 0.1), base["soil_surface"], base["soil_root"]),
        "soil_surface": (base["temp_c"], base["precip_mm"], 0.08, base["soil_root"]),
        "soil_root": (base["temp_c"], base["precip_mm"], base["soil_surface"], 0.10),
    }

    for field_name, (t_v, p_v, ss_v, sr_v) in perturbations.items():
        alt = predict_scenario("Cà Mau", t_v, p_v, ss_v, sr_v, bundle=shared_bundle)
        changed = any(
            abs(alt[m] - base_res[m]) > 1e-6
            for m in ("spei3_xgb", "spei3_rf", "spei3_lstm", "spei3_ensemble")
        )
        assert changed, f"Thay đổi đầu vào '{field_name}' không làm đổi kết quả dự báo!"


def test_scenario_permissions_server_recompute_and_audit(seeded_env, shared_bundle):
    db_path = seeded_env["db_path"]
    admin = seeded_env["admin"]
    camau = seeded_env["canbo_camau"]
    angiang = seeded_env["canbo_angiang"]
    nongdan = seeded_env["nongdan"]

    # Permissions check: nongdan can run sandbox predict, cannot save/view scenarios
    assert can(nongdan, "run_sandbox_predict") is True
    assert can(nongdan, "save_scenario", province="Cà Mau") is False
    assert can(nongdan, "view_scenarios", province="Cà Mau") is False
    assert can(camau, "save_scenario", province="Cà Mau") is True
    assert can(camau, "save_scenario", province="An Giang") is False

    base_cm = get_province_baseline("Cà Mau", bundle=shared_bundle)
    base_ag = get_province_baseline("An Giang", bundle=shared_bundle)

    # nongdan can still run live prediction
    nd_pred = predict_scenario(
        "Cà Mau",
        base_cm["temp_c"],
        base_cm["precip_mm"],
        base_cm["soil_surface"],
        base_cm["soil_root"],
        bundle=shared_bundle,
    )
    assert math.isfinite(nd_pred["spei3_ensemble"])

    sims_before = _table_count(db_path, "simulation_logs")
    audits_before = _table_count(db_path, "audit_logs")

    # canbo_camau saving for An Giang -> PermissionDenied (+0 rows)
    with pytest.raises(PermissionDenied):
        save_scenario(
            camau,
            province="An Giang",
            temp_c=base_ag["temp_c"],
            precip_mm=base_ag["precip_mm"],
            soil_surface=base_ag["soil_surface"],
            soil_root=base_ag["soil_root"],
            bundle=shared_bundle,
            db_path=db_path,
        )

    # nongdan saving -> PermissionDenied (+0 rows)
    with pytest.raises(PermissionDenied):
        save_scenario(
            nongdan,
            province="Cà Mau",
            temp_c=base_cm["temp_c"],
            precip_mm=base_cm["precip_mm"],
            soil_surface=base_cm["soil_surface"],
            soil_root=base_cm["soil_root"],
            bundle=shared_bundle,
            db_path=db_path,
        )
    with pytest.raises(PermissionDenied):
        list_scenarios(nongdan, db_path=db_path)

    assert _table_count(db_path, "simulation_logs") == sims_before
    assert _table_count(db_path, "audit_logs") == audits_before

    # R9: fake client values passed to save_scenario MUST NOT enter DB; +1 sim log & +1 audit
    saved = save_scenario(
        camau,
        province="CàMau",
        temp_c=base_cm["temp_c"],
        precip_mm=base_cm["precip_mm"],
        soil_surface=base_cm["soil_surface"],
        soil_root=base_cm["soil_root"],
        scenario="SSP5-8.5",
        note="Kiểm tra chống giả mạo số liệu",
        spei3_ensemble=999.0,
        spei3_xgb=888.0,
        severity="Giả mạo",
        bundle=shared_bundle,
        db_path=db_path,
    )
    assert _table_count(db_path, "simulation_logs") == sims_before + 1
    assert _table_count(db_path, "audit_logs") == audits_before + 1
    assert saved["province"] == "Cà Mau"
    assert saved["spei3_ensemble"] == pytest.approx(nd_pred["spei3_ensemble"])
    assert saved["spei3_xgb"] == pytest.approx(nd_pred["spei3_xgb"])
    assert saved["severity"] == nd_pred["severity"]
    assert saved["spei3_ensemble"] != pytest.approx(999.0)
    assert saved["severity"] != "Giả mạo"

    # Scoping of list_scenarios
    assert len(list_scenarios(camau, db_path=db_path)) == 1
    assert list_scenarios(angiang, db_path=db_path) == []
    assert len(list_scenarios(admin, db_path=db_path)) == 1
