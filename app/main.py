"""Streamlit login gate and navigation router for DroughtLens dashboard (R1, R3)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
for _path in (str(ROOT_DIR), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import streamlit as st

from app.ui.components import sidebar_profile_card
from app.ui.login import render_login_screen
from app.ui.session import clear_user, get_user
from app.ui.theme import inject_theme
from drought_prediction.auth.db import init_schema
from drought_prediction.auth.permissions import can
from drought_prediction.auth.service import logout
from drought_prediction.data.forecasts import normalize_forecasts

__all__ = ["normalize_forecasts"]

_LOGO_SVG_PATH = Path(__file__).resolve().parent / "ui" / "assets" / "droughtlens_logo.svg"


def _render_sidebar_chrome(user: dict) -> None:
    """Render top DroughtLens logo and bottom user profile + logout block in the sidebar."""
    if _LOGO_SVG_PATH.is_file():
        st.logo(str(_LOGO_SVG_PATH))

    with st.sidebar:
        sidebar_profile_card(
            username=str(user.get("username") or ""),
            full_name=user.get("full_name"),
            role=str(user.get("role") or ""),
            province=user.get("province"),
        )
        if st.button("🚪 Đăng xuất", key="sidebar_logout", width="stretch"):
            logout(user)
            clear_user()
            st.rerun()


def _run_app() -> None:
    user = get_user()
    st.set_page_config(
        page_title="DroughtLens — Giám sát Hạn hán ĐBSCL (SPEI-3)",
        page_icon="💧",
        layout="wide",
        initial_sidebar_state="collapsed" if user is None else "expanded",
    )
    init_schema()

    if user is None:
        login_nav = st.navigation(
            [
                st.Page(
                    render_login_screen,
                    title="Đăng nhập",
                    icon="🔐",
                    default=True,
                )
            ],
            position="hidden",
        )
        login_nav.run()
        st.stop()

    inject_theme()

    views_dir = Path(__file__).resolve().parent / "views"
    # Ordered sidebar menu: Giám sát, Mô hình, Dữ liệu, Cảnh báo, Báo cáo thực địa, Dự báo thử, Quản trị
    page_specs = (
        ("view_monitor", views_dir / "monitor.py", "Giám sát", "🌦️", True),
        ("view_models", views_dir / "models.py", "Mô hình", "🤖", False),
        ("view_data", views_dir / "data.py", "Dữ liệu", "📂", False),
        ("view_alerts", views_dir / "alerts.py", "Cảnh báo", "🚨", False),
        ("view_field_reports", views_dir / "field_reports.py", "Báo cáo thực địa", "📝", False),
        ("run_sandbox_predict", views_dir / "sandbox.py", "Dự báo thử", "🧪", False),
        ("view_admin", views_dir / "admin.py", "Quản trị", "🛠️", False),
    )
    pages = [
        st.Page(path, title=title, icon=icon, default=is_default)
        for perm, path, title, icon, is_default in page_specs
        if can(user, perm)
    ]

    if not pages:
        st.error("Tài khoản hiện tại không có quyền truy cập trang nào.")
        st.stop()

    nav = st.navigation(pages)
    _render_sidebar_chrome(user)
    nav.run()


if __name__ == "__main__":
    _run_app()
