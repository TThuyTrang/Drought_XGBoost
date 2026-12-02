"""Trang 0 – Đăng nhập: centered glassmorphic card over blurred Mekong Delta SVG."""

from __future__ import annotations

import os

import streamlit as st

from app.ui.components import login_brand_header, login_demo_divider
from app.ui.data_cache import get_login_svg_data_uri
from app.ui.session import set_user
from app.ui.theme import TOKENS, inject_theme
from drought_prediction.auth.service import authenticate_with_message

_DEMO_ACCOUNTS: tuple[tuple[str, str], ...] = (
    ("admin", "Quản trị viên (admin)"),
    ("canbo_camau", "Cán bộ Cà Mau"),
    ("canbo_angiang", "Cán bộ An Giang"),
    ("nongdan", "Nông dân"),
)


def build_login_background_css(svg_data_uri: str | None) -> str:
    """Return CSS for centered login glass card (380-400px desktop, 16px margin mobile)."""
    if svg_data_uri:
        bg_rule = (
            "linear-gradient(135deg, rgba(240, 253, 244, 0.72) 0%, "
            "rgba(224, 242, 254, 0.76) 55%, rgba(236, 254, 255, 0.78) 100%), "
            f'url("{svg_data_uri}")'
        )
    else:
        bg_rule = TOKENS["bg_gradient"]

    return f"""
    <style id="droughtlens-login-bg">
      [data-testid="stSidebar"],
      [data-testid="stSidebarCollapsedControl"] {{
        display: none !important;
      }}
      [data-testid="stAppViewContainer"] {{
        background-image: {bg_rule} !important;
        background-size: cover !important;
        background-position: center center !important;
        background-repeat: no-repeat !important;
        background-attachment: fixed !important;
      }}
      [data-testid="stMain"] {{
        min-height: 100vh !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: center !important;
      }}
      [data-testid="stMainBlockContainer"] {{
        max-width: 400px !important;
        width: 100% !important;
        margin: auto !important;
        padding: 1.25rem 0.5rem !important;
      }}
      /* Unified glass card container */
      [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlockBorderWrapper"] {{
        background: rgba(255, 255, 255, 0.82) !important;
        backdrop-filter: blur(18px) !important;
        -webkit-backdrop-filter: blur(18px) !important;
        border: 1px solid rgba(255, 255, 255, 0.94) !important;
        border-radius: 22px !important;
        padding: 1.5rem 1.4rem 1.35rem 1.4rem !important;
        box-shadow: 0 22px 52px rgba(2, 132, 199, 0.16), 0 6px 18px rgba(15, 23, 42, 0.06) !important;
      }}
      [data-testid="stForm"] {{
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
        box-shadow: none !important;
      }}
      .dl-login-hero {{
        text-align: center;
        margin-bottom: 1rem;
      }}
      .dl-login-emblem {{
        width: 52px;
        height: 52px;
        margin: 0 auto 0.65rem auto;
        border-radius: 15px;
        background: {TOKENS['cta_gradient']};
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.65rem;
        color: #FFFFFF;
        box-shadow: 0 10px 24px rgba(22, 163, 74, 0.28);
      }}
      .dl-login-brand {{
        font-size: 1.72rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        background: {TOKENS['cta_gradient']};
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.15;
      }}
      .dl-login-tagline {{
        font-size: 0.86rem;
        color: #475569;
        margin: 0.4rem auto 0 auto;
        line-height: 1.42;
      }}
      .dl-login-demo-divider {{
        margin: 0.65rem 0 0.5rem 0;
        text-align: center;
      }}
      .dl-login-hr {{
        border: none;
        border-top: 1px solid rgba(15, 23, 42, 0.1);
        margin: 0 0 0.65rem 0;
      }}
      .dl-demo-title {{
        font-size: 0.74rem;
        font-weight: 600;
        color: #64748B;
        letter-spacing: 0.01em;
      }}
      /* Mobile (<= 768px): card almost full width with 16px side margins */
      @media (max-width: 768px) {{
        [data-testid="stMainBlockContainer"] {{
          max-width: 100% !important;
          padding: 1rem 16px !important;
        }}
        [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlockBorderWrapper"] {{
          padding: 1.25rem 1.1rem 1.15rem 1.1rem !important;
          backdrop-filter: blur(6px) !important;
          -webkit-backdrop-filter: blur(6px) !important;
        }}
        .dl-login-brand {{
          font-size: 1.55rem;
        }}
      }}
    </style>
    """


def render_login_screen() -> None:
    """Render Trang 0 – Đăng nhập inside a single centered glassmorphic card."""
    inject_theme()
    svg_uri = get_login_svg_data_uri()
    st.markdown(build_login_background_css(svg_uri), unsafe_allow_html=True)

    with st.container(border=True):
        login_brand_header(
            title="DroughtLens",
            tagline="Giám sát và dự báo hạn hán SPEI-3 Đồng bằng sông Cửu Long.",
        )

        error_slot = st.empty()

        with st.form("login_form", clear_on_submit=False, border=False):
            username = st.text_input(
                "Tên đăng nhập",
                placeholder="Nhập tên đăng nhập",
                key="login_username",
            )
            password = st.text_input(
                "Mật khẩu",
                type="password",
                placeholder="Nhập mật khẩu",
                key="login_password",
            )
            submitted = st.form_submit_button(
                "Đăng nhập",
                type="primary",
                width="stretch",
            )

        if submitted:
            user, message = authenticate_with_message(username, password)
            if user is not None:
                set_user(user)
                st.rerun()
            else:
                error_slot.error(message)

        if os.environ.get("DEMO_MODE") == "1":
            login_demo_divider("Đăng nhập nhanh (chỉ hiện khi DEMO_MODE=1)")
            demo_password = os.environ.get("SEED_PASSWORD") or "123456"
            row1 = st.columns(2, gap="small")
            row2 = st.columns(2, gap="small")
            slots = [row1[0], row1[1], row2[0], row2[1]]
            for col, (uname, label) in zip(slots, _DEMO_ACCOUNTS):
                with col:
                    if st.button(label, key=f"demo_login_{uname}", width="stretch"):
                        user, message = authenticate_with_message(uname, demo_password)
                        if user is not None:
                            set_user(user)
                            st.rerun()
                        else:
                            error_slot.error(message)
