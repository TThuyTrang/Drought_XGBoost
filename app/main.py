"""Streamlit login gate and navigation router for Drought Prediction dashboard (R1, R3)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
for _path in (str(ROOT_DIR), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import streamlit as st

from app.ui.session import clear_user, get_user, set_user
from drought_prediction.auth.db import init_schema
from drought_prediction.auth.permissions import can
from drought_prediction.auth.service import authenticate_with_message, logout
from drought_prediction.data.forecasts import normalize_forecasts

__all__ = ["normalize_forecasts"]

_DEMO_ACCOUNTS: tuple[tuple[str, str], ...] = (
    ("admin", "Admin (Toàn vùng)"),
    ("canbo_camau", "Cán bộ Cà Mau"),
    ("canbo_angiang", "Cán bộ An Giang"),
    ("nongdan", "Nông dân Cà Mau"),
)


def _render_login_screen() -> None:
    st.markdown(
        """
        <style>
            [data-testid="stSidebar"],
            [data-testid="stSidebarCollapsedControl"] {
                display: none !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("🔐 Đăng nhập Hệ thống Giám sát Hạn hán ĐBSCL")
    st.caption("Vui lòng đăng nhập bằng tài khoản được cấp để sử dụng hệ thống.")

    with st.form("login_form", clear_on_submit=False):
        username = st.text_input("Tên đăng nhập", key="login_username")
        password = st.text_input("Mật khẩu", type="password", key="login_password")
        submitted = st.form_submit_button("Đăng nhập", type="primary")

    if submitted:
        user, message = authenticate_with_message(username, password)
        if user is not None:
            set_user(user)
            st.rerun()
        else:
            st.error(message)

    if os.environ.get("DEMO_MODE") == "1":
        st.divider()
        st.subheader("Đăng nhập nhanh (Demo)")
        demo_password = os.environ.get("SEED_PASSWORD") or "123456"
        cols = st.columns(len(_DEMO_ACCOUNTS))
        for col, (uname, label) in zip(cols, _DEMO_ACCOUNTS):
            with col:
                if st.button(label, key=f"demo_login_{uname}"):
                    user, message = authenticate_with_message(uname, demo_password)
                    if user is not None:
                        set_user(user)
                        st.rerun()
                    else:
                        st.error(message)


def _render_sidebar_profile(user: dict) -> None:
    with st.sidebar:
        st.markdown(f"**👤 {user.get('full_name') or user.get('username')}**")
        prov = user.get("province") or "Toàn ĐBSCL"
        st.caption(f"Vai trò: `{user.get('role')}` · Phạm vi: {prov}")
        if st.button("🚪 Đăng xuất", key="sidebar_logout"):
            logout(user)
            clear_user()
            st.rerun()
        st.divider()


def _run_app() -> None:
    user = get_user()
    st.set_page_config(
        page_title="Giám sát Hạn hán ĐBSCL (SPEI-3)",
        page_icon="🌾",
        layout="wide",
        initial_sidebar_state="collapsed" if user is None else "expanded",
    )
    init_schema()

    if user is None:
        login_nav = st.navigation(
            [
                st.Page(
                    _render_login_screen,
                    title="Đăng nhập",
                    icon="🔐",
                    default=True,
                )
            ],
            position="hidden",
        )
        login_nav.run()
        st.stop()

    _render_sidebar_profile(user)

    views_dir = Path(__file__).resolve().parent / "views"
    page_specs = (
        ("view_monitor", views_dir / "monitor.py", "Giám sát", "🌦️", True),
        ("view_alerts", views_dir / "alerts.py", "Cảnh báo", "🚨", False),
        ("view_field_reports", views_dir / "field_reports.py", "Báo cáo thực địa", "📝", False),
        ("run_sandbox_predict", views_dir / "sandbox.py", "Dự báo thử", "🧪", False),
        ("view_models", views_dir / "models.py", "Mô hình", "🤖", False),
        ("view_data", views_dir / "data.py", "Dữ liệu", "📂", False),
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
    nav.run()


if __name__ == "__main__":
    _run_app()
