"""Page-level authentication and authorization guards (R5)."""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.ui.session import get_user
from app.ui.theme import inject_theme
from drought_prediction.auth.permissions import can


def require_login() -> dict[str, Any]:
    """Ensure a user is signed in; otherwise show an error and halt page execution."""
    inject_theme()
    user = get_user()
    if user is None:
        st.error("Vui lòng đăng nhập để truy cập trang này.")
        st.stop()
    return user


def require_page(permission: str, province: str | None = None) -> dict[str, Any]:
    """Ensure current user has ``permission``; otherwise show st.error + st.stop() (R5)."""
    user = require_login()
    if not can(user, permission, province=province):
        st.error(
            f"Bạn không có quyền truy cập trang này (yêu cầu quyền: `{permission}`)."
        )
        st.stop()
    return user
