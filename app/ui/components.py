"""Reusable glassmorphic UI components for DroughtLens (Step B).

Pure presentation layer: no database calls, no authorization logic, and every
dynamic string is sanitized via ``escape_html`` to prevent XSS injection.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import streamlit as st

from app.ui.theme import (
    ALERT_STATUS_STYLES,
    ROLE_BADGE_STYLES,
    SEVERITY_COLORS,
    SEVERITY_SURFACE_COLORS,
    TOKENS,
    escape_html,
)


def severity_badge(level: str) -> str:
    """Return an HTML pill badge styled with unified drought severity tokens."""
    safe_level = escape_html(level or "Không có dữ liệu")
    dot_color = SEVERITY_COLORS.get(level, SEVERITY_COLORS["Không có dữ liệu"])
    bg_color, text_color = SEVERITY_SURFACE_COLORS.get(
        level, SEVERITY_SURFACE_COLORS["Không có dữ liệu"]
    )
    return (
        f'<span class="dl-badge" style="background:{bg_color};color:{text_color};">'
        f'<span class="dl-badge-dot" style="background:{dot_color};"></span>'
        f"{safe_level}</span>"
    )


def role_badge(role: str) -> str:
    """Return an HTML pill badge for ADMIN / OFFICER / VIEWER roles."""
    norm = str(role or "").upper()
    label, bg_color, text_color = ROLE_BADGE_STYLES.get(
        norm, (str(role or "Người dùng"), "#F1F5F9", "#334155")
    )
    return (
        f'<span class="dl-badge" style="background:{bg_color};color:{text_color};">'
        f"{escape_html(label)}</span>"
    )


def status_badge(status: str, label: str | None = None) -> str:
    """Return an HTML pill badge for alert statuses (NEW, IN_REVIEW, PUBLISHED)."""
    default_label, accent, bg_color, text_color = ALERT_STATUS_STYLES.get(
        status, (status, "#64748B", "#F1F5F9", "#334155")
    )
    shown = escape_html(label or default_label)
    return (
        f'<span class="dl-badge" style="background:{bg_color};color:{text_color};">'
        f'<span class="dl-badge-dot" style="background:{accent};"></span>'
        f"{shown}</span>"
    )


def animated_counter(
    value: float | int | None,
    decimals: int = 0,
    suffix: str = "",
    *,
    prefix: str = "",
    sign: bool = False,
) -> str:
    """Return HTML markup for an animated numeric counter with static text fallback.

    - Renders the exact formatted number immediately inside the element so environments
      without JS or CSS ``@property`` support always display the accurate static value.
    - Respects ``@media (prefers-reduced-motion: reduce)`` automatically via theme CSS.
    """
    safe_prefix = escape_html(prefix)
    safe_suffix = escape_html(suffix)
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return f'<span class="dl-counter-static">{safe_prefix}—{safe_suffix}</span>'

    num = float(value)
    fmt = f"{'+' if sign else ''}.{max(0, int(decimals))}f"
    formatted = format(num, fmt)
    safe_formatted = escape_html(formatted)

    # Pure CSS @property integer animation when non-negative integer; smooth reveal otherwise
    if decimals == 0 and num >= 0 and num == int(num) and not sign:
        target_int = int(num)
        return (
            f'<span class="dl-counter-static" data-target="{target_int}" '
            f'style="--dl-target:{target_int};">'
            f"{safe_prefix}{safe_formatted}{safe_suffix}</span>"
        )

    return (
        f'<span class="dl-counter-static">'
        f"{safe_prefix}{safe_formatted}{safe_suffix}</span>"
    )


def glass_card(
    title: str,
    body: str,
    *,
    subtitle: str | None = None,
    accent: str | None = None,
    badge_html: str = "",
    render: bool = True,
) -> str:
    """Render (or return HTML for) a glassmorphic content card with XSS-safe text."""
    border_style = f"border-left:4px solid {escape_html(accent)};" if accent else ""
    sub_html = (
        f'<div class="dl-glass-sub">{escape_html(subtitle)}</div>' if subtitle else ""
    )
    markup = (
        f'<div class="dl-glass-card" style="{border_style}">'
        f'  <div class="dl-glass-title">'
        f"    <span>{escape_html(title)}</span>"
        f"    {badge_html}"
        f"  </div>"
        f"  {sub_html}"
        f'  <div class="dl-glass-body">{escape_html(body)}</div>'
        f"</div>"
    )
    if render:
        st.markdown(markup, unsafe_allow_html=True)
    return markup


def kpi_card(
    label: str,
    value: Any,
    delta: str | None = None,
    color: str | None = None,
    *,
    numeric_value: float | int | None = None,
    decimals: int = 0,
    suffix: str = "",
    prefix: str = "",
    sign: bool = False,
    render: bool = True,
) -> str:
    """Render (or return HTML for) a glassmorphic KPI tile with optional animated counter."""
    accent = escape_html(color or TOKENS["primary_blue"])
    if numeric_value is not None:
        val_html = animated_counter(
            numeric_value,
            decimals=decimals,
            suffix=suffix,
            prefix=prefix,
            sign=sign,
        )
    else:
        val_html = f'<span class="dl-counter-static">{escape_html(value)}</span>'

    delta_html = (
        f'<div class="dl-kpi-delta">{escape_html(delta)}</div>' if delta else ""
    )
    markup = (
        f'<div class="dl-kpi-card" style="--dl-kpi-accent:{accent};">'
        f'  <div class="dl-kpi-label">{escape_html(label)}</div>'
        f'  <div class="dl-kpi-value">{val_html}</div>'
        f"  {delta_html}"
        f"</div>"
    )
    if render:
        st.markdown(markup, unsafe_allow_html=True)
    return markup


def section_header(
    title: str,
    subtitle: str = "",
    *,
    eyebrow: str = "",
    badge_html: str = "",
    render: bool = True,
) -> str:
    """Render a consistent page or section hero header."""
    eyebrow_html = (
        f'<div class="dl-section-eyebrow">{escape_html(eyebrow)}</div>'
        if eyebrow
        else ""
    )
    sub_html = (
        f'<p class="dl-section-subtitle">{escape_html(subtitle)}</p>'
        if subtitle
        else ""
    )
    markup = (
        f'<div class="dl-section-header">'
        f"  <div>"
        f"    {eyebrow_html}"
        f'    <h2 class="dl-section-title">{escape_html(title)}</h2>'
        f"    {sub_html}"
        f"  </div>"
        f"  <div>{badge_html}</div>"
        f"</div>"
    )
    if render:
        st.markdown(markup, unsafe_allow_html=True)
    return markup


def empty_state(
    message: str,
    *,
    title: str = "Chưa có dữ liệu",
    icon: str = "🌿",
    render: bool = True,
) -> str:
    """Render a clean glassmorphic empty-state callout."""
    markup = (
        f'<div class="dl-empty-state">'
        f'  <div class="dl-empty-icon">{escape_html(icon)}</div>'
        f'  <div class="dl-empty-title">{escape_html(title)}</div>'
        f'  <div class="dl-empty-msg">{escape_html(message)}</div>'
        f"</div>"
    )
    if render:
        st.markdown(markup, unsafe_allow_html=True)
    return markup


def page_header(
    title: str,
    subtitle: str = "",
    actions: Callable[[], None] | None = None,
    *,
    eyebrow: str = "",
    badge_html: str = "",
) -> None:
    """Render standardized L1 page header: title + subtitle on left, optional actions on right."""
    if actions is None:
        section_header(title, subtitle, eyebrow=eyebrow, badge_html=badge_html, render=True)
        return

    col_left, col_right = st.columns([1.65, 1.0], vertical_alignment="bottom")
    with col_left:
        section_header(title, subtitle, eyebrow=eyebrow, badge_html=badge_html, render=True)
    with col_right:
        actions()


def sidebar_profile_card(
    username: str,
    full_name: str | None,
    role: str,
    province: str | None = None,
    *,
    render: bool = True,
) -> str:
    """Render the bottom sidebar user card showing username, role_badge, and province scope."""
    display_name = escape_html(full_name or username or "Người dùng")
    safe_user = escape_html(username or "")
    scope_txt = escape_html(province or "Toàn vùng ĐBSCL (13 tỉnh)")
    badge_html = role_badge(role)
    markup = (
        f'<div class="dl-profile-card">'
        f'  <div class="dl-profile-name">{display_name}</div>'
        f'  <div style="font-size:0.76rem;color:#64748B;margin-bottom:0.4rem;">@{safe_user}</div>'
        f"  <div>{badge_html}</div>"
        f'  <div class="dl-profile-meta">📍 {scope_txt}</div>'
        f"</div>"
    )
    if render:
        st.markdown(markup, unsafe_allow_html=True)
    return markup


def login_brand_header(
    title: str = "DroughtLens",
    tagline: str = "Hệ thống giám sát và dự báo hạn hán SPEI-3 Đồng bằng sông Cửu Long.",
    *,
    render: bool = True,
) -> str:
    """Render the centered logo, brand title, and one-line intro inside the login glass card."""
    markup = (
        '<div class="dl-login-hero">'
        '  <div class="dl-login-emblem">💧</div>'
        f'  <div class="dl-login-brand">{escape_html(title)}</div>'
        f'  <p class="dl-login-tagline">{escape_html(tagline)}</p>'
        "</div>"
    )
    if render:
        st.markdown(markup, unsafe_allow_html=True)
    return markup


def login_demo_divider(
    label: str = "Đăng nhập nhanh (chỉ hiện khi DEMO_MODE=1)",
    *,
    render: bool = True,
) -> str:
    """Render a subtle horizontal rule and small caption above the 2x2 demo login buttons."""
    markup = (
        '<div class="dl-login-demo-divider">'
        '  <hr class="dl-login-hr" />'
        f'  <div class="dl-demo-title">{escape_html(label)}</div>'
        "</div>"
    )
    if render:
        st.markdown(markup, unsafe_allow_html=True)
    return markup


def kpi_grid_4(cards_html: list[str], *, render: bool = True) -> str:
    """Render a 4-column desktop / 2x2 mobile CSS grid of pre-built KPI cards."""
    markup = '<div class="dl-kpi-grid-4">' + "".join(cards_html) + "</div>"
    if render:
        st.markdown(markup, unsafe_allow_html=True)
    return markup


def card_panel_header(title: str, subtitle: str = "", *, render: bool = True) -> str:
    """Render a compact card title + muted right-side metadata label."""
    sub_html = (
        f'<span class="dl-card-panel-sub">{escape_html(subtitle)}</span>'
        if subtitle
        else ""
    )
    markup = (
        '<div class="dl-card-panel-head">'
        f'  <span class="dl-card-panel-title">{escape_html(title)}</span>'
        f"  {sub_html}"
        "</div>"
    )
    if render:
        st.markdown(markup, unsafe_allow_html=True)
    return markup


def severity_legend_bar(*, render: bool = True) -> str:
    """Render the 4-color SPEI-3 severity legend horizontally underneath the map."""
    items = (
        ("Bình thường (> -0.5)", SEVERITY_COLORS["Bình thường"]),
        ("Hạn nhẹ (-1.0 đến -0.5)", SEVERITY_COLORS["Hạn nhẹ"]),
        ("Hạn vừa (-1.5 đến -1.0)", SEVERITY_COLORS["Hạn vừa"]),
        ("Hạn nặng (< -1.5)", SEVERITY_COLORS["Hạn nặng đến cực đoan"]),
    )
    parts = [
        (
            '<span class="dl-legend-item">'
            f'<span class="dl-legend-swatch" style="background:{color};"></span>'
            f"{escape_html(label)}</span>"
        )
        for label, color in items
    ]
    markup = '<div class="dl-legend-bar">' + "".join(parts) + "</div>"
    if render:
        st.markdown(markup, unsafe_allow_html=True)
    return markup


def spei_badge(spei_val: float, severity: str) -> str:
    """Return a colored pill badge displaying SPEI-3 value tinted by severity level."""
    dot_color = SEVERITY_COLORS.get(severity, SEVERITY_COLORS["Không có dữ liệu"])
    bg_color, text_color = SEVERITY_SURFACE_COLORS.get(
        severity, SEVERITY_SURFACE_COLORS["Không có dữ liệu"]
    )
    return (
        f'<span class="dl-badge" style="background:{bg_color};color:{text_color};">'
        f'<span class="dl-badge-dot" style="background:{dot_color};"></span>'
        f"SPEI-3 {float(spei_val):.2f}</span>"
    )


def risk_province_row_card(
    rank: int,
    province: str,
    spei_val: float,
    severity: str,
    short_recommendation: str,
    full_recommendation: str,
    *,
    lpa_label: str = "",
    render: bool = True,
) -> str:
    """Render one Top-5 risk province row with rank, name, short advice, and colored SPEI badge."""
    accent = SEVERITY_COLORS.get(severity, SEVERITY_COLORS["Không có dữ liệu"])
    clean_short = short_recommendation.replace("*", "").strip()
    clean_full = full_recommendation.replace("*", "").strip()
    lpa_meta = f" · Mưa vs LPA: {lpa_label}" if lpa_label and lpa_label != "N/A" else ""
    markup = (
        f'<div class="dl-risk-card" style="--dl-risk-accent:{accent};" title="{escape_html(clean_full)}">'
        '  <div class="dl-risk-top">'
        '    <div style="display:flex;align-items:center;gap:0.5rem;">'
        f'      <span class="dl-risk-rank">#{int(rank)}</span>'
        f'      <span class="dl-risk-prov">{escape_html(province)}</span>'
        "    </div>"
        f"    {spei_badge(spei_val, severity)}"
        "  </div>"
        f'  <div class="dl-risk-rec">{escape_html(clean_short)}'
        f'    <span style="color:#64748B;font-size:0.75rem;">{escape_html(lpa_meta)}</span>'
        "  </div>"
        "</div>"
    )
    if render:
        st.markdown(markup, unsafe_allow_html=True)
    return markup


def published_alert_line_card(
    province: str,
    severity: str,
    month: str,
    spei3: float,
    recommendation: str,
    published_date: str = "",
    *,
    is_user_province: bool = False,
    render: bool = True,
) -> str:
    """Render a compact horizontal published alert line card with XSS escaping."""
    accent = SEVERITY_COLORS.get(severity, SEVERITY_COLORS["Không có dữ liệu"])
    clean_rec = recommendation.replace("*", "").strip()
    star = " ⭐ Tỉnh của bạn" if is_user_province else ""
    date_part = f" · Phát hành {published_date}" if published_date else ""
    markup = (
        f'<div class="dl-alert-card" style="--dl-alert-accent:{accent};padding:0.65rem 0.95rem;margin-bottom:0.45rem;">'
        '  <div class="dl-glass-title" style="margin-bottom:0.2rem;font-size:0.92rem;">'
        f"    <span>📍 {escape_html(province + star)} · Tháng {escape_html(month)} · SPEI-3 {float(spei3):.2f}</span>"
        f"    {severity_badge(severity)}"
        "  </div>"
        f'  <div class="dl-glass-body" style="font-size:0.84rem;">{escape_html(clean_rec)}'
        f'    <span style="color:#64748B;font-size:0.75rem;">{escape_html(date_part)}</span>'
        "  </div>"
        "</div>"
    )
    if render:
        st.markdown(markup, unsafe_allow_html=True)
    return markup


# --- Kanban Alert components (Trang 4) ---
_KANBAN_COLUMN_STYLES: dict[str, tuple[str, str, str, str]] = {
    # status: (title, accent_hex, badge_bg, badge_text)
    "NEW": ("Mới", "#DC2626", "#FEE2E2", "#991B1B"),
    "IN_REVIEW": ("Đang xử lý", "#CA8A04", "#FEF9C3", "#854D0E"),
    "PUBLISHED": ("Đã cảnh báo", "#16A34A", "#DCFCE7", "#166534"),
}


def kanban_column_header(status_key: str, count: int, *, render: bool = True) -> str:
    """Render a Kanban column header with status color badge (Mới red, Đang xử lý yellow, Đã cảnh báo green)."""
    title, accent, bg, txt = _KANBAN_COLUMN_STYLES.get(
        status_key, (status_key, "#0284C7", "#E0F2FE", "#075985")
    )
    markup = (
        f'<div class="dl-kanban-head" style="--dl-kb-color:{accent};">'
        f'  <span class="dl-kanban-title">{escape_html(title)}</span>'
        f'  <span class="dl-badge" style="background:{bg};color:{txt};">{int(count)} phiếu</span>'
        "</div>"
    )
    if render:
        st.markdown(markup, unsafe_allow_html=True)
    return markup


def _format_dd_mm(ts_str: str | None) -> str:
    s = str(ts_str or "").strip()
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return f"{s[8:10]}/{s[5:7]}"
    return s[:10] if s else "—"


def kanban_alert_card(
    alert: dict[str, Any],
    *,
    field_report_count: int | None = None,
    render: bool = True,
) -> str:
    """Render a Kanban card for an alert with source pill, SPEI-3, severity badge, and status metadata."""
    status_code = str(alert.get("status") or "NEW")
    _, accent, _, _ = _KANBAN_COLUMN_STYLES.get(
        status_code, ("", "#0284C7", "#E0F2FE", "#075985")
    )
    is_ai = str(alert.get("source") or "").upper() == "AI"
    src_label = "AI" if is_ai else "Thủ công"
    src_bg, src_fg = ("#E0F2FE", "#075985") if is_ai else ("#F1F5F9", "#334155")

    meta_lines: list[str] = []
    if alert.get("note"):
        meta_lines.append(f'<div style="font-size:0.8rem;color:#475569;margin-top:0.35rem;">💬 {escape_html(alert["note"])}</div>')

    if status_code == "IN_REVIEW":
        cnt = int(field_report_count or 0)
        meta_lines.append(
            f'<div style="font-size:0.8rem;font-weight:600;color:#0369A1;margin-top:0.4rem;">'
            f"📝 {cnt} báo cáo thực địa trong tỉnh</div>"
        )
    elif status_code == "PUBLISHED":
        pub_ddmm = _format_dd_mm(alert.get("published_at") or alert.get("updated_at"))
        actor = escape_html(alert.get("updated_by") or alert.get("created_by") or "hệ thống")
        meta_lines.append(
            f'<div style="font-size:0.78rem;font-weight:600;color:#166534;margin-top:0.4rem;">'
            f"✅ Phát hành {escape_html(pub_ddmm)} bởi {actor}</div>"
        )

    markup = (
        f'<div class="dl-alert-card" style="--dl-alert-accent:{accent};padding:0.8rem 0.9rem;margin-bottom:0.45rem;">'
        '  <div class="dl-glass-title" style="font-size:0.94rem;margin-bottom:0.3rem;">'
        f'    <span>{escape_html(alert.get("province"))}</span>'
        f'    <span class="dl-badge" style="background:{src_bg};color:{src_fg};">{src_label}</span>'
        "  </div>"
        '  <div class="dl-glass-sub" style="margin-bottom:0.4rem;">'
        f'    Tháng <strong>{escape_html(alert.get("month"))}</strong> · '
        f'    SPEI-3 <strong>{float(alert.get("spei3", 0.0)):.2f}</strong>'
        "  </div>"
        f'  <div>{severity_badge(str(alert.get("severity") or ""))}</div>'
        + "".join(meta_lines)
        + "</div>"
    )
    if render:
        st.markdown(markup, unsafe_allow_html=True)
    return markup


# --- Field Reports components (Trang 5) ---
def condition_selector_tile(
    title: str,
    subtitle: str,
    accent: str,
    *,
    selected: bool = False,
    render: bool = True,
) -> str:
    """Render one condition tile in the 2x2 grid (min-height >= 64px on mobile)."""
    cls = "dl-condition-tile dl-selected" if selected else "dl-condition-tile"
    check = "✓ " if selected else ""
    markup = (
        f'<div class="{cls}" style="--dl-tile-accent:{escape_html(accent)};">'
        f'  <div style="font-size:0.88rem;font-weight:700;color:#0F172A;margin-bottom:0.2rem;">'
        f"    {check}{escape_html(title)}"
        "  </div>"
        f'  <div style="font-size:0.76rem;color:#64748B;line-height:1.35;">{escape_html(subtitle)}</div>'
        "</div>"
    )
    if render:
        st.markdown(markup, unsafe_allow_html=True)
    return markup


# --- Sandbox components (Trang 6) ---
def ssp_selector_card(
    ssp_key: str,
    title: str,
    delta_text: str,
    accent: str,
    *,
    selected: bool = False,
    render: bool = True,
) -> str:
    """Render a climate scenario card with accent border highlight when active."""
    ring = f"box-shadow:0 0 0 2px {escape_html(accent)};" if selected else ""
    markup = (
        f'<div class="dl-glass-card" style="padding:0.7rem 0.85rem;margin-bottom:0.4rem;'
        f'border-top:3px solid {escape_html(accent)};{ring}">'
        f'  <div style="font-weight:800;font-size:0.9rem;color:#0F172A;">{escape_html(ssp_key)}</div>'
        f'  <div style="font-size:0.75rem;color:#475569;">{escape_html(title)}</div>'
        f'  <div style="font-size:0.78rem;font-weight:700;color:{escape_html(accent)};margin-top:0.2rem;">'
        f"    {escape_html(delta_text)}"
        "  </div>"
        "</div>"
    )
    if render:
        st.markdown(markup, unsafe_allow_html=True)
    return markup


def ensemble_result_hero_card(
    province: str,
    spei_ensemble: float,
    severity: str,
    lpa_deficit_pct: float,
    lpa_precip_mm: float,
    *,
    render: bool = True,
) -> str:
    """Render the primary Ensemble SPEI-3 hero result card on Sandbox right column."""
    accent = SEVERITY_COLORS.get(severity, SEVERITY_COLORS["Không có dữ liệu"])
    markup = (
        f'<div class="dl-glass-card" style="border-top:4px solid {accent};padding:1.15rem 1.3rem;">'
        '  <div class="dl-glass-title" style="margin-bottom:0.35rem;">'
        f'    <span style="font-size:0.84rem;text-transform:uppercase;letter-spacing:0.05em;color:#64748B;">'
        f"      Weighted Ensemble · {escape_html(province)}"
        "    </span>"
        f"    {severity_badge(severity)}"
        "  </div>"
        f'  <div style="font-size:2.35rem;font-weight:800;letter-spacing:-0.03em;color:{accent};line-height:1.1;font-variant-numeric:tabular-nums;">'
        f"    SPEI-3 {float(spei_ensemble):.3f}"
        "  </div>"
        '  <div style="font-size:0.86rem;color:#334155;margin-top:0.45rem;">'
        f"    Lệch mưa so với LPA cùng tháng: <strong>{float(lpa_deficit_pct):+.1f}%</strong> "
        f"    <span style=\"color:#64748B;\">(LPA: {float(lpa_precip_mm):.1f} mm)</span>"
        "  </div>"
        "</div>"
    )
    if render:
        st.markdown(markup, unsafe_allow_html=True)
    return markup


def model_spread_bar(
    min_val: float,
    max_val: float,
    spread: float,
    *,
    render: bool = True,
) -> str:
    """Render the min-max dispersion bar across models (explicitly NOT a confidence interval)."""
    # Map SPEI-3 [-3, +3] onto 0%..100%
    def _pos(v: float) -> float:
        return max(0.0, min(100.0, (float(v) + 3.0) / 6.0 * 100.0))

    left_pct = _pos(min_val)
    width_pct = max(3.5, _pos(max_val) - left_pct)
    markup = (
        '<div class="dl-glass-card" style="padding:0.85rem 1rem;">'
        '  <div class="dl-glass-title" style="font-size:0.88rem;margin-bottom:0.2rem;">'
        "    <span>Độ phân tán giữa các mô hình (min – max)</span>"
        f'    <span style="font-size:0.82rem;color:#0284C7;font-weight:700;">{float(min_val):.2f} → {float(max_val):.2f} (Δ {float(spread):.2f})</span>'
        "  </div>"
        '  <div class="dl-spread-track">'
        f'    <div class="dl-spread-range" style="left:{left_pct:.1f}%;width:{width_pct:.1f}%;"></div>'
        "  </div>"
        '  <div style="display:flex;justify-content:space-between;font-size:0.72rem;color:#64748B;">'
        "    <span>-3.0 (Cực đoan)</span><span>-1.5</span><span>-0.5</span><span>0.0</span><span>+3.0 (Ẩm)</span>"
        "  </div>"
        "</div>"
    )
    if render:
        st.markdown(markup, unsafe_allow_html=True)
    return markup
