"""Admin management view: user administration and read-only Audit Log (ADMIN only)."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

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

    st.subheader("Danh sách tài khoản")
    if users:
        users_df = pd.DataFrame(
            [
                {
                    "ID": u["id"],
                    "Tên đăng nhập": u["username"],
                    "Họ tên": u["full_name"],
                    "Vai trò": u["role"],
                    "Tỉnh": u["province"] or "Toàn vùng (NULL)",
                    "Trạng thái": "Đang hoạt động" if u["is_active"] else "Đã vô hiệu hóa",
                    "Sai mật khẩu": u["failed_attempts"],
                    "Khóa đến": u["locked_until"] or "—",
                    "Ngày tạo": u["created_at"],
                }
                for u in users
            ]
        )
        st.dataframe(users_df, width="stretch", hide_index=True)
    else:
        st.info("Chưa có tài khoản nào trong hệ thống.")

    st.divider()
    with st.expander("➕ Tạo tài khoản mới", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            new_username = st.text_input(
                "Tên đăng nhập (duy nhất)",
                value="",
                placeholder="vd: canbo_bentre",
                key="admin_create_username",
            )
            new_role = st.selectbox(
                "Vai trò",
                options=list(ROLES),
                index=1,
                key="admin_create_role",
            )
        with c2:
            new_full_name = st.text_input(
                "Họ và tên",
                value="",
                placeholder="vd: Cán bộ Thủy lợi Bến Tre",
                key="admin_create_fullname",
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

        if st.button("Tạo tài khoản", type="primary", key="admin_create_submit"):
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

    if users:
        st.divider()
        st.subheader("Quản lý mật khẩu & trạng thái tài khoản")
        usernames = [u["username"] for u in users]
        target_username = st.selectbox(
            "Chọn tài khoản thao tác",
            options=usernames,
            key="admin_action_target",
        )
        target_user = next(u for u in users if u["username"] == target_username)
        is_self = target_username == admin_user.get("username")

        col_reset, col_status = st.columns(2)
        with col_reset:
            st.markdown("**🔑 Đặt lại mật khẩu**")
            reset_pw = st.text_input(
                f"Mật khẩu mới (tối thiểu {MIN_PASSWORD_LENGTH} ký tự)",
                type="password",
                value="",
                key="admin_reset_password",
            )
            if st.button("Đặt lại mật khẩu", key="admin_reset_btn"):
                try:
                    reset_user_password(admin_user, target_username, reset_pw)
                    st.success(
                        f"Đã đặt lại mật khẩu và mở khóa (nếu có) cho tài khoản **{target_username}**."
                    )
                    st.rerun()
                except (PermissionDenied, ValueError, LookupError) as exc:
                    st.error(str(exc))

        with col_status:
            st.markdown("**⚙️ Trạng thái hoạt động**")
            if is_self:
                st.button(
                    "Vô hiệu hóa tài khoản",
                    disabled=True,
                    key="admin_toggle_active_disabled",
                )
                st.caption("Không thể tự vô hiệu hóa tài khoản quản trị đang đăng nhập.")
            elif target_user["is_active"]:
                if st.button(
                    "🚫 Vô hiệu hóa tài khoản",
                    key="admin_deactivate_btn",
                ):
                    try:
                        set_user_active(admin_user, target_username, is_active=False)
                        st.success(f"Đã vô hiệu hóa tài khoản **{target_username}**.")
                        st.rerun()
                    except (PermissionDenied, ValueError, LookupError) as exc:
                        st.error(str(exc))
            else:
                if st.button(
                    "✅ Kích hoạt lại tài khoản",
                    key="admin_reactivate_btn",
                ):
                    try:
                        set_user_active(admin_user, target_username, is_active=True)
                        st.success(f"Đã kích hoạt lại tài khoản **{target_username}**.")
                        st.rerun()
                    except (PermissionDenied, ValueError, LookupError) as exc:
                        st.error(str(exc))


def _render_audit_tab(admin_user: dict) -> None:
    if not can(admin_user, "view_audit"):
        st.error("Bạn không có quyền xem Audit Log.")
        return

    st.subheader("📜 Nhật ký Hệ thống (Audit Log — chỉ đọc)")
    st.caption("Nhật ký chỉ ghi thêm (append-only); hệ thống không cho phép sửa hoặc xóa bản ghi.")

    opts = list_audit_filter_options(admin_user)
    today = date.today()
    default_from = today - timedelta(days=365)

    c1, c2, c3, c4 = st.columns(4)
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

    p1, p2 = st.columns([1, 1])
    with p1:
        page_size = st.selectbox(
            "Số dòng mỗi trang",
            options=[10, 20, 50],
            index=1,
            key="audit_page_size",
        )

    # First query count/pages cleanly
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

    st.info(
        f"Tổng cộng **{page_data['total']:,}** bản ghi · "
        f"Trang **{page_data['page']} / {page_data['total_pages']}**"
    )

    if not page_data["items"]:
        st.warning("Không có bản ghi audit nào phù hợp với bộ lọc hiện tại.")
        return

    audit_df = pd.DataFrame(page_data["items"]).rename(
        columns={
            "id": "ID",
            "ts": "Thời gian (UTC)",
            "username": "Tài khoản",
            "role": "Vai trò",
            "action": "Hành động",
            "province": "Tỉnh",
            "detail": "Chi tiết",
        }
    )
    st.dataframe(audit_df, width="stretch", hide_index=True)


def render_admin_page() -> None:
    """Render the Quản trị page (ADMIN only)."""
    user = require_page("view_admin")

    st.title("🛠️ Quản trị Hệ thống")
    st.caption("Quản lý tài khoản người dùng và tra cứu nhật ký hoạt động (chỉ dành cho ADMIN).")

    tab_users, tab_audit = st.tabs(["👥 Quản lý tài khoản", "📜 Audit Log"])
    with tab_users:
        _render_users_tab(user)
    with tab_audit:
        _render_audit_tab(user)


render_admin_page()
