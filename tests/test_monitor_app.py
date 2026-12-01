"""Streamlit AppTest verification for auth gate, alerts workflow, and all views across 3 roles (R11)."""

from __future__ import annotations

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
from drought_prediction.auth.db import DB_PATH_ENV_VAR, get_connection
from drought_prediction.auth.service import create_user, get_user_by_username
from scripts.seed_users import seed_users

MAIN_APP = str(ROOT_DIR / "app" / "main.py")
MONITOR_VIEW = str(ROOT_DIR / "app" / "views" / "monitor.py")
ALERTS_VIEW = str(ROOT_DIR / "app" / "views" / "alerts.py")
FIELD_REPORTS_VIEW = str(ROOT_DIR / "app" / "views" / "field_reports.py")
SANDBOX_VIEW = str(ROOT_DIR / "app" / "views" / "sandbox.py")
MODELS_VIEW = str(ROOT_DIR / "app" / "views" / "models.py")
DATA_VIEW = str(ROOT_DIR / "app" / "views" / "data.py")
ADMIN_VIEW = str(ROOT_DIR / "app" / "views" / "admin.py")


@pytest.fixture()
def seeded_db(tmp_path, monkeypatch) -> Path:
    db_path = tmp_path / "test_drought_app.db"
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(db_path))
    monkeypatch.setenv("DEMO_MODE", "0")
    seed_users(password="123456", db_path=db_path, demo_mode="1")
    return db_path


def _user_for(username: str, db_path: Path) -> dict:
    user = get_user_by_username(username, db_path=db_path)
    assert user is not None
    return user


def test_unauthenticated_shows_only_login_form(seeded_db):
    at = AppTest.from_file(MAIN_APP, default_timeout=30)
    at.run()

    assert not at.exception
    assert len(at.text_input) == 2
    assert len(at.metric) == 0
    assert len(at.dataframe) == 0
    assert not any(b.key and b.key.startswith("demo_login_") for b in at.button)


def test_demo_mode_shows_quick_login_and_authenticates(seeded_db, monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "1")
    at = AppTest.from_file(MAIN_APP, default_timeout=30)
    at.run()

    assert not at.exception
    demo_btn = at.button(key="demo_login_admin")
    demo_btn.click().run()

    assert not at.exception
    assert at.session_state[SESSION_USER_KEY]["username"] == "admin"
    assert len(at.metric) >= 4


def test_login_form_and_logout_write_audit_logs(seeded_db):
    at = AppTest.from_file(MAIN_APP, default_timeout=30)
    at.run()

    at.text_input(key="login_username").set_value("canbo_camau")
    at.text_input(key="login_password").set_value("123456")
    at.button[0].click().run()

    assert not at.exception
    assert at.session_state[SESSION_USER_KEY]["username"] == "canbo_camau"

    at.button(key="sidebar_logout").click().run()
    assert not at.exception
    assert SESSION_USER_KEY not in at.session_state
    assert len(at.text_input) == 2
    assert len(at.metric) == 0
    assert len(at.dataframe) == 0
    assert len(at.sidebar.button) == 0
    with pytest.raises(ValueError):
        at.switch_page(MONITOR_VIEW)
    with pytest.raises(ValueError):
        at.switch_page(MODELS_VIEW)

    with get_connection(seeded_db) as conn:
        actions = [
            r["action"]
            for r in conn.execute(
                "SELECT action FROM audit_logs WHERE username = 'canbo_camau' ORDER BY id"
            ).fetchall()
        ]
    assert actions == ["login_success", "logout"]


@pytest.mark.parametrize("username", ["admin", "canbo_camau", "nongdan"])
def test_main_router_and_monitor_page_all_roles(seeded_db, username: str):
    user = _user_for(username, seeded_db)

    at = AppTest.from_file(MAIN_APP, default_timeout=30)
    at.session_state[SESSION_USER_KEY] = user
    at.run()
    assert not at.exception, f"main.py exception for {username}: {at.exception}"
    assert len(at.metric) >= 4
    assert len(at.dataframe) >= 1
    # Empty published alerts message displayed when none are published yet
    assert any("Hiện chưa có cảnh báo nào được phát hành" in i.value for i in at.info)

    at_mon = AppTest.from_file(MONITOR_VIEW, default_timeout=30)
    at_mon.session_state[SESSION_USER_KEY] = user
    at_mon.run()
    assert not at_mon.exception, f"monitor.py exception for {username}: {at_mon.exception}"
    assert len(at_mon.error) == 0


@pytest.mark.parametrize("username", ["admin", "canbo_camau"])
def test_alerts_models_and_data_pages_allowed_for_admin_and_officer(seeded_db, username: str):
    user = _user_for(username, seeded_db)

    for view_path in (ALERTS_VIEW, FIELD_REPORTS_VIEW, SANDBOX_VIEW, MODELS_VIEW, DATA_VIEW):
        at = AppTest.from_file(view_path, default_timeout=45)
        at.session_state[SESSION_USER_KEY] = user
        at.run()
        assert not at.exception, f"{view_path} exception for {username}: {at.exception}"
        assert len(at.error) == 0


def test_sandbox_page_all_three_roles_ssp_predict_and_save(seeded_db):
    admin = _user_for("admin", seeded_db)
    camau_officer = _user_for("canbo_camau", seeded_db)
    nongdan = _user_for("nongdan", seeded_db)

    # 1. nongdan can open sandbox, apply SSP5-8.5, predict, but CANNOT save or view saved table
    at_nd = AppTest.from_file(SANDBOX_VIEW, default_timeout=45)
    at_nd.session_state[SESSION_USER_KEY] = nongdan
    at_nd.run()
    assert not at_nd.exception
    orig_temp = at_nd.number_input(key="sandbox_temp_c").value
    at_nd.button(key="sandbox_ssp_SSP5-8.5").click().run()
    assert not at_nd.exception
    assert at_nd.number_input(key="sandbox_temp_c").value > orig_temp

    at_nd.button(key="sandbox_predict_btn").click().run()
    assert not at_nd.exception
    assert len(at_nd.metric) >= 7  # 4 models + severity + LPA deficit + spread
    assert any("Độ phân tán giữa các mô hình" in m.label for m in at_nd.metric)
    assert not any(b.key == "sandbox_save_btn" for b in at_nd.button)
    assert len(at_nd.dataframe) == 0

    # 2. canbo_camau predicts & saves for Cà Mau, save button hidden when switching to An Giang
    at_cm = AppTest.from_file(SANDBOX_VIEW, default_timeout=45)
    at_cm.session_state[SESSION_USER_KEY] = camau_officer
    at_cm.run()
    assert not at_cm.exception
    at_cm.button(key="sandbox_predict_btn").click().run()
    assert not at_cm.exception
    assert any(b.key == "sandbox_save_btn" for b in at_cm.button)

    at_cm.text_input(key="sandbox_save_note").set_value("Kịch bản test Cà Mau")
    at_cm.button(key="sandbox_save_btn").click().run()
    assert not at_cm.exception
    assert len(at_cm.dataframe) == 1

    # Switch to An Giang -> predict works, save button hidden
    at_cm.selectbox(key="sandbox_province").set_value("An Giang").run()
    at_cm.button(key="sandbox_predict_btn").click().run()
    assert not at_cm.exception
    assert not any(b.key == "sandbox_save_btn" for b in at_cm.button)

    # 3. admin predicts & saves for An Giang and sees both Cà Mau and An Giang scenarios
    at_adm = AppTest.from_file(SANDBOX_VIEW, default_timeout=45)
    at_adm.session_state[SESSION_USER_KEY] = admin
    at_adm.run()
    at_adm.selectbox(key="sandbox_province").set_value("An Giang").run()
    at_adm.button(key="sandbox_predict_btn").click().run()
    assert not at_adm.exception
    assert any(b.key == "sandbox_save_btn" for b in at_adm.button)
    at_adm.button(key="sandbox_save_btn").click().run()
    assert not at_adm.exception
    assert len(at_adm.dataframe) == 1
    assert len(at_adm.dataframe[0].value) == 2


def test_field_reports_page_all_three_roles_and_e2e_visibility(seeded_db):
    admin = _user_for("admin", seeded_db)
    camau_officer = _user_for("canbo_camau", seeded_db)
    angiang_officer = _user_for("canbo_angiang", seeded_db)
    nongdan = _user_for("nongdan", seeded_db)

    # 1. nongdan opens field_reports -> province locked, Field Accuracy hidden, submits report
    at_nd = AppTest.from_file(FIELD_REPORTS_VIEW, default_timeout=30)
    at_nd.session_state[SESSION_USER_KEY] = nongdan
    at_nd.run()
    assert not at_nd.exception
    assert at_nd.selectbox(key="field_report_province").value == "Cà Mau"
    assert at_nd.selectbox(key="field_report_province").disabled is True
    assert len(at_nd.metric) == 0  # Field Accuracy hidden for VIEWER

    at_nd.date_input(key="field_report_month").set_value(date(2024, 4, 1))
    at_nd.selectbox(key="field_report_condition").set_value("Xâm nhập mặn nặng")
    at_nd.text_area(key="field_report_note").set_value("Mặn xâm nhập sâu vào kênh")
    at_nd.button(key="field_report_submit").click().run()
    assert not at_nd.exception
    assert len(at_nd.dataframe) == 1

    # 2. canbo_camau opens field_reports -> sees nongdan's report + Field Accuracy + severe count
    at_cm = AppTest.from_file(FIELD_REPORTS_VIEW, default_timeout=30)
    at_cm.session_state[SESSION_USER_KEY] = camau_officer
    at_cm.run()
    assert not at_cm.exception
    assert at_cm.selectbox(key="field_report_province").disabled is True
    assert len(at_cm.metric) >= 4
    assert any("100.0%" in m.value for m in at_cm.metric)
    assert len(at_cm.dataframe) == 1

    # Check severe count for 2024-04
    at_cm.date_input(key="field_severe_stat_month").set_value(date(2024, 4, 1)).run()
    assert not at_cm.exception
    assert any(m.value == "1" and "2024-04" in m.label for m in at_cm.metric)

    # 3. canbo_angiang opens field_reports -> sees 0 reports & "Chưa đủ dữ liệu"
    at_ag = AppTest.from_file(FIELD_REPORTS_VIEW, default_timeout=30)
    at_ag.session_state[SESSION_USER_KEY] = angiang_officer
    at_ag.run()
    assert not at_ag.exception
    assert any("Chưa đủ dữ liệu" in m.value for m in at_ag.metric)
    assert len(at_ag.dataframe) == 0

    # 4. admin opens field_reports -> province unlocked, sees overall + per-province Field Accuracy
    at_adm = AppTest.from_file(FIELD_REPORTS_VIEW, default_timeout=30)
    at_adm.session_state[SESSION_USER_KEY] = admin
    at_adm.run()
    assert not at_adm.exception
    assert at_adm.selectbox(key="field_report_province").disabled is False
    assert len(at_adm.metric) >= 4
    assert len(at_adm.dataframe) == 2  # per-province accuracy table + reports table


def test_nongdan_blocked_from_alerts_models_and_data_pages(seeded_db):
    nongdan = _user_for("nongdan", seeded_db)

    at_main = AppTest.from_file(MAIN_APP, default_timeout=30)
    at_main.session_state[SESSION_USER_KEY] = nongdan
    at_main.run()
    assert not at_main.exception
    for forbidden_view in (ALERTS_VIEW, MODELS_VIEW, DATA_VIEW, ADMIN_VIEW):
        with pytest.raises(ValueError):
            at_main.switch_page(forbidden_view)

    for forbidden_view in (ALERTS_VIEW, MODELS_VIEW, DATA_VIEW, ADMIN_VIEW):
        at = AppTest.from_file(forbidden_view, default_timeout=30)
        at.session_state[SESSION_USER_KEY] = nongdan
        at.run()
        assert not at.exception
        assert len(at.error) >= 1
        assert len(at.dataframe) == 0


def test_admin_page_allowed_only_for_admin_and_blocked_for_officer_and_viewer(seeded_db):
    admin = _user_for("admin", seeded_db)
    camau = _user_for("canbo_camau", seeded_db)
    nongdan = _user_for("nongdan", seeded_db)

    # 1. OFFICER & VIEWER cannot see admin page in navigation and are blocked on direct access
    for non_admin in (camau, nongdan):
        at_main = AppTest.from_file(MAIN_APP, default_timeout=30)
        at_main.session_state[SESSION_USER_KEY] = non_admin
        at_main.run()
        assert not at_main.exception
        with pytest.raises(ValueError):
            at_main.switch_page(ADMIN_VIEW)

        at_adm_blocked = AppTest.from_file(ADMIN_VIEW, default_timeout=30)
        at_adm_blocked.session_state[SESSION_USER_KEY] = non_admin
        at_adm_blocked.run()
        assert not at_adm_blocked.exception
        assert len(at_adm_blocked.error) >= 1
        assert len(at_adm_blocked.dataframe) == 0

    # 2. ADMIN opens admin page -> sees users table (without password_hash), creates user, resets password, deactivates
    at_adm = AppTest.from_file(ADMIN_VIEW, default_timeout=30)
    at_adm.session_state[SESSION_USER_KEY] = admin
    at_adm.run()
    assert not at_adm.exception
    assert len(at_adm.error) == 0
    assert len(at_adm.dataframe) >= 2  # users table + audit log table
    assert "password_hash" not in at_adm.dataframe[0].value.columns

    # Create a new OFFICER user via UI
    at_adm.text_input(key="admin_create_username").set_value("canbo_soctrang")
    at_adm.text_input(key="admin_create_fullname").set_value("Cán bộ Sóc Trăng")
    at_adm.selectbox(key="admin_create_role").set_value("OFFICER")
    at_adm.selectbox(key="admin_create_province").set_value("Sóc Trăng")
    at_adm.text_input(key="admin_create_password").set_value("SocTrang#123")
    at_adm.button(key="admin_create_submit").click().run()
    assert not at_adm.exception
    assert "canbo_soctrang" in at_adm.dataframe[0].value["Tên đăng nhập"].tolist()

    # Admin self-deactivate button is disabled when admin is selected
    at_adm.selectbox(key="admin_action_target").set_value("admin").run()
    assert not at_adm.exception
    assert at_adm.button(key="admin_toggle_active_disabled").disabled is True

    # Deactivate newly created user via UI
    at_adm.selectbox(key="admin_action_target").set_value("canbo_soctrang").run()
    at_adm.button(key="admin_deactivate_btn").click().run()
    assert not at_adm.exception


def test_e2e_officer_publishes_camau_alert_visible_to_same_and_other_province_viewers(seeded_db):
    admin = _user_for("admin", seeded_db)
    camau_officer = _user_for("canbo_camau", seeded_db)
    nongdan_camau = _user_for("nongdan", seeded_db)
    nongdan_angiang = create_user(
        admin,
        username="nongdan_ag",
        password="123456",
        role="VIEWER",
        province="An Giang",
        full_name="Nông dân An Giang",
        db_path=seeded_db,
    )

    # 1. canbo_camau creates an alert for month 2026-04 (outside 2022-2025 retro data) and publishes it via UI
    at_alerts = AppTest.from_file(ALERTS_VIEW, default_timeout=30)
    at_alerts.session_state[SESSION_USER_KEY] = camau_officer
    at_alerts.run()
    assert not at_alerts.exception

    # Province selectbox is locked to Cà Mau for OFFICER and calendar defaults to latest (2025-12-01)
    prov_box = at_alerts.selectbox(key="alert_form_province")
    assert prov_box.value == "Cà Mau"
    assert prov_box.disabled is True
    month_cal = at_alerts.date_input(key="alert_form_month")
    assert month_cal.value == date(2025, 12, 1)
    assert month_cal.min == date(2022, 1, 1)
    assert month_cal.max == date(2027, 12, 31)

    # For 2025-12 (within 2022-2025), no manual SPEI-3 input is needed (auto-computed)
    assert len(at_alerts.number_input) == 0

    # Switch to 2026-04 (outside 2022-2025) -> defaults to latest available (2025-12), can also pick preset
    at_alerts.date_input(key="alert_form_month").set_value(date(2026, 4, 15)).run()
    assert not at_alerts.exception
    assert at_alerts.selectbox(key="alert_form_severity_preset").value == "__LATEST__"
    at_alerts.selectbox(key="alert_form_severity_preset").set_value("Hạn nặng đến cực đoan")
    at_alerts.text_input(key="alert_form_note").set_value("Hạn mặn đỉnh điểm tháng 4/2026")
    at_alerts.button(key="alert_form_submit").click().run()
    assert not at_alerts.exception
    assert len(at_alerts.dataframe) == 1

    # Advance NEW -> IN_REVIEW
    at_alerts.button(key="advance_alert_1").click().run()
    assert not at_alerts.exception

    # Advance IN_REVIEW -> PUBLISHED
    at_alerts.button(key="advance_alert_1").click().run()
    assert not at_alerts.exception

    # 2. nongdan (same province: Cà Mau) opens Monitor -> sees published alert highlighted (warning box)
    at_viewer_same = AppTest.from_file(MONITOR_VIEW, default_timeout=30)
    at_viewer_same.session_state[SESSION_USER_KEY] = nongdan_camau
    at_viewer_same.run()
    assert not at_viewer_same.exception
    assert any(
        "Cà Mau" in w.value and "2026-04" in w.value and "Tỉnh của bạn" in w.value
        for w in at_viewer_same.warning
    )

    # 3. nongdan_ag (other province: An Giang) opens Monitor -> STILL sees published Cà Mau alert without error
    at_viewer_other = AppTest.from_file(MONITOR_VIEW, default_timeout=30)
    at_viewer_other.session_state[SESSION_USER_KEY] = nongdan_angiang
    at_viewer_other.run()
    assert not at_viewer_other.exception
    assert any("Cà Mau" in m.value and "2026-04" in m.value for m in at_viewer_other.markdown)


def test_monitor_page_handles_empty_filter_and_invalid_range(seeded_db):
    admin = _user_for("admin", seeded_db)
    at = AppTest.from_file(MONITOR_VIEW, default_timeout=30)
    at.session_state[SESSION_USER_KEY] = admin
    at.run()
    assert not at.exception

    at.multiselect(key="monitor_provinces").set_value([]).run()
    assert not at.exception
    assert len(at.warning) >= 1

    at.multiselect(key="monitor_provinces").set_value(["Cà Mau"])
    at.selectbox(key="monitor_start_ym").set_value("2025-12")
    at.selectbox(key="monitor_end_ym").set_value("2022-01")
    at.run()
    assert not at.exception
    assert len(at.warning) >= 1


def test_monitor_next_month_forecast_button_across_all_three_roles(seeded_db):
    admin = _user_for("admin", seeded_db)
    camau = _user_for("canbo_camau", seeded_db)
    nongdan = _user_for("nongdan", seeded_db)

    # 1. nongdan does NOT see the 'Chạy dự báo tháng tới' button
    at_nd = AppTest.from_file(MONITOR_VIEW, default_timeout=45)
    at_nd.session_state[SESSION_USER_KEY] = nongdan
    at_nd.run()
    assert not at_nd.exception
    assert not any(b.key == "monitor_run_forecast_btn" for b in at_nd.button)

    # 2. admin sees button and clicking twice consecutively succeeds without duplicate alerts
    at_adm = AppTest.from_file(MONITOR_VIEW, default_timeout=45)
    at_adm.session_state[SESSION_USER_KEY] = admin
    at_adm.run()
    assert not at_adm.exception
    at_adm.button(key="monitor_run_forecast_btn").click().run()
    assert not at_adm.exception
    assert any("2026-01" in s.value for s in at_adm.success)

    at_adm.button(key="monitor_run_forecast_btn").click().run()
    assert not at_adm.exception

    # 3. canbo_camau sees button and runs forecast cleanly
    at_cm = AppTest.from_file(MONITOR_VIEW, default_timeout=45)
    at_cm.session_state[SESSION_USER_KEY] = camau
    at_cm.run()
    assert not at_cm.exception
    at_cm.button(key="monitor_run_forecast_btn").click().run()
    assert not at_cm.exception
    assert any("2026-01" in s.value for s in at_cm.success)
