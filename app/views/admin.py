"""Trang 7 – Quản trị (2 tab Người dùng 62/38 + Nhật ký hệ thống phân trang, chỉ ADMIN)."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from app.ui.components import card_panel_header, empty_state, page_header, role_badge
from app.ui.guards import require_page
from drought_prediction.auth.permissions import ROLES, PermissionDenied, can
from drought_prediction.auth.service import (
    MIN_PASSWORD_LENGTH,
    DuplicateUsernameError,
    create_user,
    list_audit_filter_options,
    list_users,
    query_audit_logs,
    reset_user_password,
    set_user_active,
)
from drought_prediction.data.provinces import STANDARD_PROVINCES


def _render_users_tab(admin_user: dict) -> None:
    users = list_users(admin_user)

    # Desktop 62/38 split: Left = users table + actions; Right = Create new user form
    col_list, col_create = st.columns([62, 38], gap="medium")

    with col_list:
        with st.container(border=True):
            card_panel_header("👥 Danh sách người dùng", f"{len(users)} tài khoản (ẩn password_hash)")
            if users:
                users_df = pd.DataFrame(
                    [
                        {
                            "ID": u["id"],
                            "Tên đăng nhập": u["username"],
                            "Họ tên": u["full_name"],
                            "Vai trò": u["role"],
                            "Tỉnh": u["province"] or "Toàn vùng",
                            "Trạng thái": "🟢 Hoạt động" if u["is_active"] else "🔴 Vô hiệu",
                            "Sai MK": u["failed_attempts"],
                            "Khóa đến": u["locked_until"] or "—",
                        }
                        for u in users
                    ]
                )
                st.dataframe(users_df, width="stretch", hide_index=True)
            else:
                empty_state("Chưa có tài khoản nào trong hệ thống.", title="Danh sách trống", icon="👥")

        if users:
            with st.container(border=True):
                card_panel_header("🔐 Thao tác tài khoản", "Đặt lại mật khẩu · Vô hiệu hóa")
                usernames = [u["username"] for u in users]
                target_username = st.selectbox(
                    "Chọn tài khoản thao tác",
                    options=usernames,
                    key="admin_action_target",
                )
                target_user = next(u for u in users if u["username"] == target_username)
                is_self = target_username == admin_user.get("username")

                st.markdown(role_badge(str(target_user["role"])), unsafe_allow_html=True)

                c_reset, c_status = st.columns(2, gap="small")
                with c_reset:
                    reset_pw = st.text_input(
                        f"Mật khẩu mới (≥ {MIN_PASSWORD_LENGTH} ký tự)",
                        type="password",
                        value="",
                        key="admin_reset_password",
                    )
                    if st.button("🔑 Đặt lại MK", key="admin_reset_btn", width="stretch"):
                        try:
                            reset_user_password(admin_user, target_username, reset_pw)
                            st.success(f"Đã đặt lại mật khẩu cho **{target_username}**.")
                            st.rerun()
                        except (PermissionDenied, ValueError, LookupError) as exc:
                            st.error(str(exc))

                with c_status:
                    st.caption("Trạng thái kích hoạt")
                    if is_self:
                        st.button(
                            "Vô hiệu",
                            disabled=True,
                            key="admin_toggle_active_disabled",
                            width="stretch",
                        )
                        st.caption("Không thể tự vô hiệu hóa tài khoản đang đăng nhập.")
                    elif target_user["is_active"]:
                        if st.button("🚫 Vô hiệu", key="admin_deactivate_btn", width="stretch"):
                            try:
                                set_user_active(admin_user, target_username, is_active=False)
                                st.success(f"Đã vô hiệu hóa **{target_username}**.")
                                st.rerun()
                            except (PermissionDenied, ValueError, LookupError) as exc:
                                st.error(str(exc))
                    else:
                        if st.button("✅ Kích hoạt lại", key="admin_reactivate_btn", width="stretch"):
                            try:
                                set_user_active(admin_user, target_username, is_active=True)
                                st.success(f"Đã kích hoạt lại **{target_username}**.")
                                st.rerun()
                            except (PermissionDenied, ValueError, LookupError) as exc:
                                st.error(str(exc))

    with col_create:
        with st.container(border=True):
            card_panel_header("➕ Tạo tài khoản mới", "Mật khẩu ban đầu ≥ 6 ký tự")
            new_username = st.text_input(
                "Tên đăng nhập (duy nhất)",
                value="",
                placeholder="vd: canbo_bentre",
                key="admin_create_username",
            )
            new_full_name = st.text_input(
                "Họ tên",
                value="",
                placeholder="vd: Cán bộ Thủy lợi Bến Tre",
                key="admin_create_fullname",
            )
            new_role = st.selectbox(
                "Vai trò",
                options=list(ROLES),
                index=1,
                key="admin_create_role",
            )
            if new_role == "ADMIN":
                st.selectbox(
                    "Tỉnh (ADMIN không gắn tỉnh)",
                    options=["Toàn vùng (NULL)"],
                    index=0,
                    disabled=True,
                    key="admin_create_province_admin",
                )
                chosen_province: str | None = None
            else:
                chosen_province = st.selectbox(
                    "Tỉnh (bắt buộc với OFFICER / VIEWER)",
                    options=list(STANDARD_PROVINCES),
                    key="admin_create_province",
                )

            new_password = st.text_input(
                f"Mật khẩu ban đầu (tối thiểu {MIN_PASSWORD_LENGTH} ký tự)",
                type="password",
                value="",
                key="admin_create_password",
            )

            if st.button("➕ Tạo tài khoản", type="primary", key="admin_create_submit", width="stretch"):
                try:
                    created = create_user(
                        admin_user,
                        username=new_username,
                        password=new_password,
                        role=new_role,
                        province=chosen_province,
                        full_name=new_full_name,
                    )
                    st.success(
                        f"Đã tạo tài khoản **{created['username']}** "
                        f"(`{created['role']}` — {created['province'] or 'Toàn vùng'})."
                    )
                    st.rerun()
                except (DuplicateUsernameError, PermissionDenied, ValueError) as exc:
                    st.error(str(exc))


def _render_audit_tab(admin_user: dict) -> None:
    if not can(admin_user, "view_audit"):
        st.error("Bạn không có quyền xem Nhật ký hệ thống.")
        return

    with st.container(border=True):
        card_panel_header("📜 Nhật ký hệ thống (chỉ đọc)", "Append-only — không cho phép sửa hoặc xóa")

        opts = list_audit_filter_options(admin_user)
        today = date.today()
        default_from = today - timedelta(days=365)

        c1, c2, c3, c4 = st.columns(4, gap="small")
        with c1:
            filter_user = st.selectbox(
                "Tài khoản",
                options=["Tất cả", *opts["usernames"]],
                key="audit_filter_user",
            )
        with c2:
            filter_action = st.selectbox(
                "Hành động",
                options=["Tất cả", *opts["actions"]],
                key="audit_filter_action",
            )
        with c3:
            date_from = st.date_input(
                "Từ ngày",
                value=default_from,
                format="YYYY-MM-DD",
                key="audit_filter_from",
            )
        with c4:
            date_to = st.date_input(
                "Đến ngày",
                value=today + timedelta(days=1),
                format="YYYY-MM-DD",
                key="audit_filter_to",
            )

        eff_from = date_from.isoformat() if isinstance(date_from, date) else None
        eff_to = date_to.isoformat() if isinstance(date_to, date) else None
        if eff_from and eff_to and eff_from > eff_to:
            st.warning("Ngày bắt đầu không được lớn hơn ngày kết thúc.")
            return

        p1, p2 = st.columns([1, 1], gap="small")
        with p1:
            page_size = st.selectbox(
                "Số dòng mỗi trang",
                options=[10, 20, 50],
                index=1,
                key="audit_page_size",
            )

        preview = query_audit_logs(
            admin_user,
            username=filter_user,
            action=filter_action,
            date_from=eff_from,
            date_to=eff_to,
            page=1,
            page_size=page_size,
        )
        total_pages = preview["total_pages"]

        with p2:
            current_page = int(
                st.number_input(
                    f"Trang (1 – {total_pages})",
                    min_value=1,
                    max_value=total_pages,
                    value=1,
                    step=1,
                    key="audit_page_num",
                )
            )

        page_data = (
            preview
            if current_page == 1
            else query_audit_logs(
                admin_user,
                username=filter_user,
                action=filter_action,
                date_from=eff_from,
                date_to=eff_to,
                page=current_page,
                page_size=page_size,
            )
        )

        st.caption(
            f"Tổng cộng **{page_data['total']:,}** bản ghi · "
            f"Trang **{page_data['page']} / {page_data['total_pages']}**"
        )

        if not page_data["items"]:
            empty_state(
                "Không có bản ghi nhật ký nào phù hợp với bộ lọc hiện tại.",
                title="Không có bản ghi",
                icon="📜",
            )
            return

        audit_df = pd.DataFrame(page_data["items"]).rename(
            columns={
                "id": "ID",
                "ts": "Thời gian",
                "username": "Tài khoản",
                "role": "Vai trò",
                "action": "Hành động",
                "province": "Tỉnh",
                "detail": "Chi tiết",
            }
        )
        st.dataframe(
            audit_df[["Thời gian", "Tài khoản", "Vai trò", "Hành động", "Tỉnh", "Chi tiết"]],
            width="stretch",
            hide_index=True,
        )


def render_admin_page() -> None:
    """Render Trang 7 – Quản trị (chỉ ADMIN)."""
    user = require_page("view_admin")

    page_header(
        "Quản trị hệ thống",
        "Quản lý tài khoản người dùng và nhật ký hoạt động (chỉ dành cho ADMIN)",
        eyebrow="DroughtLens · Trung tâm Quản trị",
        badge_html=role_badge(str(user.get("role") or "")),
    )

    tab_users, tab_audit = st.tabs(["👥 Người dùng", "📜 Nhật ký hệ thống"])
    with tab_users:
        _render_users_tab(user)
    with tab_audit:
        _render_audit_tab(user)


render_admin_page()
