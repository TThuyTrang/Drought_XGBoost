"""Session state helpers for authenticated user context (testable via AppTest)."""

from __future__ import annotations

from typing import Any

import streamlit as st

SESSION_USER_KEY = "auth_user"


def get_user() -> dict[str, Any] | None:
    """Return the current authenticated user dict from session_state, or None."""
    user = st.session_state.get(SESSION_USER_KEY)
    return user if isinstance(user, dict) else None


def set_user(user: dict[str, Any]) -> None:
    """Store a sanitized copy of the authenticated user in session_state."""
    safe_copy = {k: v for k, v in user.items() if k != "password_hash"}
    st.session_state[SESSION_USER_KEY] = safe_copy


def clear_user() -> None:
    """Clear authenticated user and transient UI state from session_state."""
    st.session_state.clear()
