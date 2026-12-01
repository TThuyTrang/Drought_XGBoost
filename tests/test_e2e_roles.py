"""Step 8 end-to-end role matrix, cross-role workflow, and static rule verification tests."""

from __future__ import annotations

import ast
import sys
from datetime import date
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
for _p in (str(ROOT_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.ui.session import SESSION_USER_KEY
from drought_prediction.auth.db import DB_PATH_ENV_VAR
from drought_prediction.auth.service import get_user_by_username
from scripts.seed_users import seed_users

MAIN_APP = str(ROOT_DIR / "app" / "main.py")
ALL_VIEWS: dict[str, str] = {
    "monitor": str(ROOT_DIR / "app" / "views" / "monitor.py"),
    "alerts": str(ROOT_DIR / "app" / "views" / "alerts.py"),
    "field_reports": str(ROOT_DIR / "app" / "views" / "field_reports.py"),
    "sandbox": str(ROOT_DIR / "app" / "views" / "sandbox.py"),
    "models": str(ROOT_DIR / "app" / "views" / "models.py"),
    "data": str(ROOT_DIR / "app" / "views" / "data.py"),
    "admin": str(ROOT_DIR / "app" / "views" / "admin.py"),
}

EXPECTED_ALLOWED_VIEWS: dict[str, set[str]] = {
    "admin": {"monitor", "alerts", "field_reports", "sandbox", "models", "data", "admin"},
    "canbo_camau": {"monitor", "alerts", "field_reports", "sandbox", "models", "data"},
    "canbo_angiang": {"monitor", "alerts", "field_reports", "sandbox", "models", "data"},
    "nongdan": {"monitor", "field_reports", "sandbox"},
}


@pytest.fixture()
def seeded_e2e_db(tmp_path, monkeypatch) -> Path:
    db_path = tmp_path / "e2e_drought_app.db"
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(db_path))
    monkeypatch.setenv("DEMO_MODE", "0")
    seed_users(password="123456", db_path=db_path, demo_mode="1")
    return db_path


@pytest.mark.parametrize("username", ["admin", "canbo_camau", "canbo_angiang", "nongdan"])
def test_e2e_every_role_opens_allowed_pages_and_blocks_forbidden_pages(
    seeded_e2e_db: Path, username: str
):
    allowed = EXPECTED_ALLOWED_VIEWS[username]
    forbidden = set(ALL_VIEWS.keys()) - allowed

    # 1. Real login through app/main.py login form
    at_main = AppTest.from_file(MAIN_APP, default_timeout=45)
    at_main.run()
    assert not at_main.exception
    at_main.text_input(key="login_username").set_value(username)
    at_main.text_input(key="login_password").set_value("123456")
    at_main.button[0].click().run()
    assert not at_main.exception
    assert at_main.session_state[SESSION_USER_KEY]["username"] == username

    # 2. Switch to every allowed page in the role's navigation menu -> 0 exception, 0 st.error
    for view_key in sorted(allowed):
        at_main.switch_page(ALL_VIEWS[view_key]).run()
        assert not at_main.exception, f"{username} crashed on allowed page {view_key}: {at_main.exception}"
        assert len(at_main.error) == 0, f"{username} got unexpected error on {view_key}: {at_main.error}"

    # 3. Every page NOT in menu: absent from st.navigation AND blocked on direct access
    user = get_user_by_username(username, db_path=seeded_e2e_db)
    assert user is not None

    for view_key in sorted(forbidden):
        with pytest.raises(ValueError):
            at_main.switch_page(ALL_VIEWS[view_key])

        at_direct = AppTest.from_file(ALL_VIEWS[view_key], default_timeout=30)
        at_direct.session_state[SESSION_USER_KEY] = user
        at_direct.run()
        assert not at_direct.exception, f"Direct access to {view_key} raised exception for {username}"
        assert len(at_direct.error) >= 1, f"Direct access to {view_key} was NOT blocked for {username}"
        assert len(at_direct.dataframe) == 0


def test_cross_role_end_to_end_workflow_with_full_audit_trail(seeded_e2e_db: Path):
    admin = get_user_by_username("admin", db_path=seeded_e2e_db)
    camau = get_user_by_username("canbo_camau", db_path=seeded_e2e_db)
    angiang = get_user_by_username("canbo_angiang", db_path=seeded_e2e_db)
    nongdan = get_user_by_username("nongdan", db_path=seeded_e2e_db)
    assert all(u is not None for u in (admin, camau, angiang, nongdan))

    # Step A: canbo_camau runs t+1 forecast on Giám sát
    at_cm_mon = AppTest.from_file(ALL_VIEWS["monitor"], default_timeout=45)
    at_cm_mon.session_state[SESSION_USER_KEY] = camau
    at_cm_mon.run()
    assert not at_cm_mon.exception
    at_cm_mon.button(key="monitor_run_forecast_btn").click().run()
    assert not at_cm_mon.exception

    # Step B: canbo_camau creates a Cà Mau alert (2024-04) and publishes it (NEW -> IN_REVIEW -> PUBLISHED)
    at_cm_alerts = AppTest.from_file(ALL_VIEWS["alerts"], default_timeout=30)
    at_cm_alerts.session_state[SESSION_USER_KEY] = camau
    at_cm_alerts.run()
    assert not at_cm_alerts.exception

    at_cm_alerts.date_input(key="alert_form_month").set_value(date(2024, 4, 1)).run()
    at_cm_alerts.text_input(key="alert_form_note").set_value("Cảnh báo hạn mặn E2E Cà Mau")
    at_cm_alerts.button(key="alert_form_submit").click().run()
    assert not at_cm_alerts.exception

    at_cm_alerts.button(key="advance_alert_1").click().run()  # NEW -> IN_REVIEW
    assert not at_cm_alerts.exception
    at_cm_alerts.button(key="advance_alert_1").click().run()  # IN_REVIEW -> PUBLISHED
    assert not at_cm_alerts.exception

    # Step C: nongdan opens Giám sát -> sees the published Cà Mau alert highlighted at top
    at_nd_mon = AppTest.from_file(ALL_VIEWS["monitor"], default_timeout=30)
    at_nd_mon.session_state[SESSION_USER_KEY] = nongdan
    at_nd_mon.run()
    assert not at_nd_mon.exception
    assert any(
        "Cà Mau" in w.value and "2024-04" in w.value and "Tỉnh của bạn" in w.value
        for w in at_nd_mon.warning
    )

    # Step D: nongdan submits a field report for Cà Mau (2024-04)
    at_nd_fr = AppTest.from_file(ALL_VIEWS["field_reports"], default_timeout=30)
    at_nd_fr.session_state[SESSION_USER_KEY] = nongdan
    at_nd_fr.run()
    assert not at_nd_fr.exception
    at_nd_fr.date_input(key="field_report_month").set_value(date(2024, 4, 1))
    at_nd_fr.selectbox(key="field_report_condition").set_value("Xâm nhập mặn nặng")
    at_nd_fr.text_area(key="field_report_note").set_value("Báo cáo E2E từ nông dân Cà Mau")
    at_nd_fr.button(key="field_report_submit").click().run()
    assert not at_nd_fr.exception

    # Step E: canbo_camau sees nongdan's report; canbo_angiang does NOT
    at_cm_fr = AppTest.from_file(ALL_VIEWS["field_reports"], default_timeout=30)
    at_cm_fr.session_state[SESSION_USER_KEY] = camau
    at_cm_fr.run()
    assert not at_cm_fr.exception
    assert len(at_cm_fr.dataframe) == 1
    assert "nongdan" in at_cm_fr.dataframe[0].value["Người gửi"].tolist()

    at_ag_fr = AppTest.from_file(ALL_VIEWS["field_reports"], default_timeout=30)
    at_ag_fr.session_state[SESSION_USER_KEY] = angiang
    at_ag_fr.run()
    assert not at_ag_fr.exception
    assert len(at_ag_fr.dataframe) == 0

    # Step F: admin opens Quản trị -> Audit Log contains every action from this workflow
    at_adm = AppTest.from_file(ALL_VIEWS["admin"], default_timeout=30)
    at_adm.session_state[SESSION_USER_KEY] = admin
    at_adm.run()
    assert not at_adm.exception
    assert len(at_adm.dataframe) >= 2
    audit_df = at_adm.dataframe[1].value
    observed_actions = set(audit_df["Hành động"].tolist())
    for expected_action in (
        "forecast_run",
        "alert_created",
        "alert_in_review",
        "alert_published",
        "field_report_submitted",
    ):
        assert expected_action in observed_actions, f"Missing audit action: {expected_action}"


def test_static_rules_r2_r5_r8_and_no_deprecated_use_container_width():
    # R2: No file in app/views or app/ui may import app.main
    for folder in (ROOT_DIR / "app" / "views", ROOT_DIR / "app" / "ui"):
        for py_file in folder.glob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            assert "from app.main" not in content, f"R2 violation in {py_file}"
            tree = ast.parse(content)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("app.main"):
                    pytest.fail(f"R2 violation in {py_file}: {node.module}")
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "app.main" or alias.name.startswith("app.main."):
                            pytest.fail(f"R2 violation in {py_file}: {alias.name}")

    # R5: Every view file calls require_page(...)
    for view_file in (ROOT_DIR / "app" / "views").glob("*.py"):
        if view_file.name == "__init__.py":
            continue
        content = view_file.read_text(encoding="utf-8")
        assert "require_page(" in content, f"R5 violation: {view_file} missing require_page()"

    # R8: st.cache_data ONLY allowed in app/ui/data_cache.py for static CSV/JSON files (never DB)
    allowed_cache_file = (ROOT_DIR / "app" / "ui" / "data_cache.py").resolve()
    for base in (ROOT_DIR / "app", ROOT_DIR / "src" / "drought_prediction"):
        for py_file in base.rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            if "cache_data" in content:
                assert py_file.resolve() == allowed_cache_file, (
                    f"R8 violation: cache_data found outside data_cache.py in {py_file}"
                )
                assert "sqlite3" not in content and "get_connection" not in content

    # No deprecated use_container_width in app/
    for py_file in (ROOT_DIR / "app").rglob("*.py"):
        assert "use_container_width" not in py_file.read_text(encoding="utf-8"), (
            f"Deprecated use_container_width found in {py_file}"
        )
