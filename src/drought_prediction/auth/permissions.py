"""Single-source-of-truth RBAC permission matrix and authorization helpers (R4)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from drought_prediction.data.provinces import normalize_province

ROLES: tuple[str, ...] = ("ADMIN", "OFFICER", "VIEWER")
SCOPES: tuple[str, ...] = ("all", "own_province", "own_user", "none")


class PermissionDenied(PermissionError):
    """Raised when an actor lacks permission for a requested operation or scope."""


# Single RBAC matrix: {permission: {role: scope}} where scope in {'all', 'own_province', 'own_user', 'none'}.
# Subsequent steps should ONLY append new permission rows to this dict.
PERMISSIONS: dict[str, dict[str, str]] = {
    "view_monitor": {"ADMIN": "all", "OFFICER": "all", "VIEWER": "all"},
    "view_models": {"ADMIN": "all", "OFFICER": "all", "VIEWER": "none"},
    "view_data": {"ADMIN": "all", "OFFICER": "all", "VIEWER": "none"},
    "download_data": {"ADMIN": "all", "OFFICER": "all", "VIEWER": "none"},
    "view_admin": {"ADMIN": "all", "OFFICER": "none", "VIEWER": "none"},
    "manage_users": {"ADMIN": "all", "OFFICER": "none", "VIEWER": "none"},
    "view_audit": {"ADMIN": "all", "OFFICER": "none", "VIEWER": "none"},
    "view_alerts": {"ADMIN": "all", "OFFICER": "own_province", "VIEWER": "none"},
    "create_alert": {"ADMIN": "all", "OFFICER": "own_province", "VIEWER": "none"},
    "update_alert": {"ADMIN": "all", "OFFICER": "own_province", "VIEWER": "none"},
    "view_published_alerts": {"ADMIN": "all", "OFFICER": "all", "VIEWER": "all"},
    "submit_field_report": {"ADMIN": "all", "OFFICER": "own_province", "VIEWER": "own_province"},
    "view_field_reports": {"ADMIN": "all", "OFFICER": "own_province", "VIEWER": "own_user"},
    "view_field_accuracy": {"ADMIN": "all", "OFFICER": "own_province", "VIEWER": "none"},
    "run_sandbox_predict": {"ADMIN": "all", "OFFICER": "all", "VIEWER": "all"},
    "save_scenario": {"ADMIN": "all", "OFFICER": "own_province", "VIEWER": "none"},
    "view_scenarios": {"ADMIN": "all", "OFFICER": "own_province", "VIEWER": "none"},
    "run_forecast": {"ADMIN": "all", "OFFICER": "own_province", "VIEWER": "none"},
}


def _extract_field(user: Any, key: str) -> Any:
    if user is None:
        return None
    if isinstance(user, Mapping):
        return user.get(key)
    return getattr(user, key, None)


def can(
    user: Any,
    permission: str,
    province: str | None = None,
    *,
    owner_username: str | None = None,
) -> bool:
    """Return True iff ``user`` has ``permission`` within the required scope."""
    if user is None:
        return False

    role = _extract_field(user, "role")
    if not isinstance(role, str) or role not in ROLES:
        return False

    perm_rules = PERMISSIONS.get(permission)
    if perm_rules is None:
        return False

    scope = perm_rules.get(role, "none")
    if scope == "all":
        return True

    if scope == "own_province":
        user_prov = normalize_province(_extract_field(user, "province"))
        if user_prov is None:
            return False
        if province is None:
            return True
        target_prov = normalize_province(province)
        return target_prov is not None and target_prov == user_prov

    if scope == "own_user":
        uname = _extract_field(user, "username")
        if not isinstance(uname, str) or not uname.strip():
            return False
        if owner_username is None:
            return True
        return str(owner_username).strip() == uname.strip()

    return False


def require(
    user: Any,
    permission: str,
    province: str | None = None,
    *,
    owner_username: str | None = None,
) -> None:
    """Enforce ``can(user, permission, province, owner_username)`` or raise ``PermissionDenied``."""
    if not can(user, permission, province=province, owner_username=owner_username):
        username = _extract_field(user, "username") or "<anonymous>"
        role = _extract_field(user, "role") or "<none>"
        scope_note = f" (tỉnh: {province})" if province is not None else ""
        raise PermissionDenied(
            f"Người dùng '{username}' (vai trò {role}) không có quyền '{permission}'{scope_note}."
        )
