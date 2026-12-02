"""Centralized Design System tokens, severity colors, and global CSS theme (Step A).

Verified CSS selectors against Streamlit ``1.67.0`` (``data-testid`` hooks:
``stAppViewContainer``, ``stHeader``, ``stSidebar``, ``stSidebarNavLink``,
``stMetric``, ``stExpander``, ``stDataFrame``, ``stHorizontalBlock``,
``stFormSubmitButton``, ``stButton``).
"""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from drought_prediction.analytics.drought_classifier import classify_spei3

TESTED_STREAMLIT_VERSION = "1.67.0"

TOKENS: dict[str, str] = {
    "font_family": "'Inter', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
    "primary_green": "#16A34A",
    "primary_green_dark": "#15803D",
    "primary_green_soft": "#DCFCE7",
    "primary_blue": "#0284C7",
    "primary_blue_dark": "#0369A1",
    "primary_blue_soft": "#E0F2FE",
    "accent_teal": "#0D9488",
    "bg_gradient": "linear-gradient(135deg, #F0FDF4 0%, #EFF6FF 48%, #ECFEFF 100%)",
    "sidebar_gradient": "linear-gradient(180deg, #ECFDF5 0%, #F0F9FF 55%, #E0F2FE 100%)",
    "cta_gradient": "linear-gradient(135deg, #16A34A 0%, #0284C7 100%)",
    "cta_gradient_hover": "linear-gradient(135deg, #15803D 0%, #0369A1 100%)",
    "glass_bg": "rgba(255, 255, 255, 0.74)",
    "glass_bg_strong": "rgba(255, 255, 255, 0.88)",
    "glass_border": "rgba(255, 255, 255, 0.85)",
    "glass_stroke": "rgba(15, 23, 42, 0.08)",
    "text_primary": "#0F172A",
    "text_secondary": "#334155",
    "text_muted": "#64748B",
    "radius_sm": "10px",
    "radius_md": "16px",
    "radius_lg": "22px",
    "radius_pill": "999px",
    "shadow_sm": "0 4px 14px rgba(15, 23, 42, 0.06)",
    "shadow_md": "0 12px 32px rgba(2, 132, 199, 0.10), 0 4px 12px rgba(15, 23, 42, 0.05)",
    "shadow_lg": "0 20px 50px rgba(2, 132, 199, 0.14), 0 8px 20px rgba(15, 23, 42, 0.08)",
    "space_xs": "0.35rem",
    "space_sm": "0.75rem",
    "space_md": "1.15rem",
    "space_lg": "1.65rem",
}

# Unified drought severity palette shared across maps, badges, KPIs, and charts
SEVERITY_COLORS: dict[str, str] = {
    "Bình thường": "#16A34A",
    "Hạn nhẹ": "#EAB308",
    "Hạn vừa": "#EA580C",
    "Hạn nặng đến cực đoan": "#DC2626",
    "Không có dữ liệu": "#94A3B8",
}

SEVERITY_SURFACE_COLORS: dict[str, tuple[str, str]] = {
    "Bình thường": ("#DCFCE7", "#166534"),
    "Hạn nhẹ": ("#FEF9C3", "#854D0E"),
    "Hạn vừa": ("#FFEDD5", "#9A3412"),
    "Hạn nặng đến cực đoan": ("#FEE2E2", "#991B1B"),
    "Không có dữ liệu": ("#F1F5F9", "#475569"),
}

ROLE_BADGE_STYLES: dict[str, tuple[str, str, str]] = {
    "ADMIN": ("Quản trị viên", "#DBEAFE", "#1E40AF"),
    "OFFICER": ("Cán bộ thủy lợi", "#CCFBF1", "#115E59"),
    "VIEWER": ("Nông dân", "#DCFCE7", "#166534"),
}

ALERT_STATUS_STYLES: dict[str, tuple[str, str, str, str]] = {
    # status: (display_label, accent_border, soft_bg, text_color)
    "NEW": ("Mới tạo", "#0284C7", "#E0F2FE", "#075985"),
    "IN_REVIEW": ("Đang xử lý", "#EA580C", "#FFEDD5", "#9A3412"),
    "PUBLISHED": ("Đã cảnh báo", "#DC2626", "#FEE2E2", "#991B1B"),
}

MODEL_PALETTE: dict[str, str] = {
    "weighted_ensemble": "#0284C7",
    "xgboost": "#16A34A",
    "lstm": "#7C3AED",
    "random_forest": "#EA580C",
    "seasonal_persistence": "#64748B",
    "actual_spei_3m": "#0F172A",
}


def escape_html(value: Any) -> str:
    """Escape any user-supplied or database string before interpolating into HTML."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def severity_color_for_spei(val: float | None) -> tuple[str, str]:
    """Return ``(severity_label, hex_color)`` using unified design-system tokens.

    Exact boundaries match ``classify_spei3``:
    - ``> -0.5`` -> Bình thường (``#16A34A``)
    - ``[-1.0, -0.5]`` -> Hạn nhẹ (``#EAB308``)
    - ``[-1.5, -1.0)`` -> Hạn vừa (``#EA580C``)
    - ``< -1.5`` -> Hạn nặng đến cực đoan (``#DC2626``)
    """
    label, _ = classify_spei3(val)
    return label, SEVERITY_COLORS.get(label, SEVERITY_COLORS["Không có dữ liệu"])


def get_theme_css() -> str:
    """Return the global CSS stylesheet string (tested on Streamlit 1.67.0)."""
    t = TOKENS
    return f"""
    <style id="droughtlens-theme">
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

      :root {{
        --dl-font: {t['font_family']};
        --dl-green: {t['primary_green']};
        --dl-green-dark: {t['primary_green_dark']};
        --dl-green-soft: {t['primary_green_soft']};
        --dl-blue: {t['primary_blue']};
        --dl-blue-dark: {t['primary_blue_dark']};
        --dl-blue-soft: {t['primary_blue_soft']};
        --dl-teal: {t['accent_teal']};
        --dl-text: {t['text_primary']};
        --dl-text-sec: {t['text_secondary']};
        --dl-text-muted: {t['text_muted']};
        --dl-glass: {t['glass_bg']};
        --dl-glass-strong: {t['glass_bg_strong']};
        --dl-border: {t['glass_border']};
        --dl-stroke: {t['glass_stroke']};
        --dl-radius-sm: {t['radius_sm']};
        --dl-radius-md: {t['radius_md']};
        --dl-radius-lg: {t['radius_lg']};
        --dl-shadow-sm: {t['shadow_sm']};
        --dl-shadow-md: {t['shadow_md']};
        --dl-shadow-lg: {t['shadow_lg']};
      }}

      html, body, [class*="css"], .stApp {{
        font-family: var(--dl-font) !important;
        color: var(--dl-text);
        overflow-x: clip;
      }}

      /* Page background gradient */
      [data-testid="stAppViewContainer"] {{
        background: {t['bg_gradient']} !important;
        background-attachment: fixed;
      }}

      /* Keep header transparent so sidebar toggle remains usable on desktop & mobile */
      [data-testid="stHeader"] {{
        background: rgba(255, 255, 255, 0.0) !important;
      }}
      [data-testid="stDecoration"],
      [data-testid="stAppDeployButton"],
      .stAppDeployButton,
      [data-testid="stToolbarActions"],
      footer,
      #MainMenu {{
        visibility: hidden !important;
        display: none !important;
        height: 0 !important;
      }}

      /* L2: Desktop max content width ~1280px, centered */
      [data-testid="stMainBlockContainer"] {{
        padding-top: 2rem !important;
        padding-bottom: 3rem !important;
        max-width: 1280px !important;
        margin-left: auto !important;
        margin-right: auto !important;
      }}

      /* Sidebar styling (Streamlit 1.67.0): Logo top -> Nav middle -> Profile pushed to bottom */
      [data-testid="stSidebar"] {{
        background: {t['sidebar_gradient']} !important;
        border-right: 1px solid rgba(2, 132, 199, 0.14);
        box-shadow: 4px 0 24px rgba(15, 23, 42, 0.04);
      }}
      [data-testid="stSidebarContent"] {{
        display: flex !important;
        flex-direction: column !important;
        min-height: 100vh !important;
      }}
      [data-testid="stSidebarHeader"] {{
        padding: 1rem 0.9rem 0.55rem 0.9rem !important;
        border-bottom: 1px solid rgba(2, 132, 199, 0.12);
        margin-bottom: 0.35rem;
      }}
      [data-testid="stSidebarHeader"] img[data-testid="stLogo"] {{
        height: 40px !important;
        max-width: 196px !important;
        object-fit: contain !important;
      }}
      [data-testid="stSidebarNav"] {{
        flex: 1 1 auto !important;
        padding-top: 0.35rem !important;
      }}
      [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
        margin-top: auto !important;
        padding: 0.85rem 0.85rem 1rem 0.85rem !important;
        border-top: 1px solid rgba(2, 132, 199, 0.14);
      }}
      [data-testid="stSidebarNavLink"] {{
        border-radius: 12px !important;
        margin: 0.15rem 0.45rem !important;
        padding: 0.5rem 0.75rem !important;
        transition: all 0.2s ease !important;
        color: var(--dl-text-sec) !important;
        font-weight: 500 !important;
      }}
      [data-testid="stSidebarNavLink"]:hover {{
        background: rgba(255, 255, 255, 0.75) !important;
        transform: translateX(2px);
      }}
      [data-testid="stSidebarNavLink"][aria-current="page"] {{
        background: {t['cta_gradient']} !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        box-shadow: 0 6px 16px rgba(2, 132, 199, 0.24) !important;
      }}
      [data-testid="stSidebarNavLink"][aria-current="page"] span,
      [data-testid="stSidebarNavLink"][aria-current="page"] p {{
        color: #FFFFFF !important;
      }}

      /* Sidebar brand & bottom profile card */
      .dl-sidebar-brand {{
        display: flex;
        align-items: center;
        gap: 0.65rem;
        padding: 0.65rem 0.85rem;
        margin: 0.25rem 0.35rem 0.85rem 0.35rem;
        background: rgba(255, 255, 255, 0.78);
        border: 1px solid rgba(255, 255, 255, 0.9);
        border-radius: 14px;
        box-shadow: var(--dl-shadow-sm);
      }}
      .dl-sidebar-logo {{
        width: 36px;
        height: 36px;
        border-radius: 10px;
        background: {t['cta_gradient']};
        display: inline-flex;
        align-items: center;
        justify-content: center;
        color: #FFFFFF;
        font-size: 1.15rem;
        font-weight: 800;
        flex-shrink: 0;
        box-shadow: 0 4px 12px rgba(22, 163, 74, 0.25);
      }}
      .dl-sidebar-title {{
        font-size: 1.02rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: {t['cta_gradient']};
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.15;
      }}
      .dl-sidebar-sub {{
        font-size: 0.72rem;
        color: var(--dl-text-muted);
        font-weight: 500;
      }}
      .dl-profile-card {{
        background: rgba(255, 255, 255, 0.82);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.92);
        border-radius: 14px;
        padding: 0.8rem 0.9rem;
        margin: 0.5rem 0.1rem 0.6rem 0.1rem;
        box-shadow: var(--dl-shadow-sm);
      }}
      .dl-profile-name {{
        font-size: 0.92rem;
        font-weight: 700;
        color: var(--dl-text);
        margin-bottom: 0.35rem;
        line-height: 1.25;
      }}
      .dl-profile-meta {{
        font-size: 0.78rem;
        color: var(--dl-text-muted);
        margin-top: 0.35rem;
      }}

      /* Primary gradient buttons & touch targets */
      .stButton > button,
      [data-testid="stFormSubmitButton"] > button,
      [data-testid="stDownloadButton"] > button {{
        border-radius: 12px !important;
        font-weight: 600 !important;
        min-height: 42px;
        transition: transform 0.18s ease, box-shadow 0.18s ease, filter 0.18s ease !important;
      }}
      .stButton > button[kind="primary"],
      [data-testid="stFormSubmitButton"] > button[kind="primary"],
      [data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"],
      [data-testid="stDownloadButton"] > button {{
        background: {t['cta_gradient']} !important;
        color: #FFFFFF !important;
        border: none !important;
        box-shadow: 0 6px 18px rgba(2, 132, 199, 0.24) !important;
      }}
      .stButton > button[kind="primary"]:hover,
      [data-testid="stFormSubmitButton"] > button[kind="primary"]:hover,
      [data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"]:hover,
      [data-testid="stDownloadButton"] > button:hover {{
        background: {t['cta_gradient_hover']} !important;
        transform: translateY(-1px);
        box-shadow: 0 10px 24px rgba(2, 132, 199, 0.32) !important;
      }}
      .stButton > button[kind="secondary"] {{
        background: rgba(255, 255, 255, 0.84) !important;
        border: 1px solid rgba(2, 132, 199, 0.22) !important;
        color: var(--dl-text) !important;
      }}
      .stButton > button[kind="secondary"]:hover {{
        background: #FFFFFF !important;
        border-color: var(--dl-blue) !important;
        transform: translateY(-1px);
      }}

      /* Glassmorphism primitives */
      .dl-glass-card {{
        background: var(--dl-glass);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid var(--dl-border);
        border-radius: var(--dl-radius-md);
        padding: 1.1rem 1.25rem;
        box-shadow: var(--dl-shadow-md);
        margin-bottom: 0.85rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
      }}
      .dl-glass-card:hover {{
        box-shadow: var(--dl-shadow-lg);
      }}
      .dl-glass-title {{
        font-size: 1rem;
        font-weight: 700;
        color: var(--dl-text);
        margin: 0 0 0.35rem 0;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        flex-wrap: wrap;
      }}
      .dl-glass-sub {{
        font-size: 0.82rem;
        color: var(--dl-text-muted);
        margin-bottom: 0.45rem;
      }}
      .dl-glass-body {{
        font-size: 0.92rem;
        color: var(--dl-text-sec);
        line-height: 1.55;
      }}

      /* Section header */
      .dl-section-header {{
        display: flex;
        align-items: flex-end;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
        margin: 0.25rem 0 1.1rem 0;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid rgba(15, 23, 42, 0.08);
      }}
      .dl-section-eyebrow {{
        font-size: 0.73rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--dl-blue);
        margin-bottom: 0.2rem;
      }}
      .dl-section-title {{
        font-size: 1.65rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: var(--dl-text);
        margin: 0;
        line-height: 1.2;
      }}
      .dl-section-subtitle {{
        font-size: 0.9rem;
        color: var(--dl-text-muted);
        margin: 0.3rem 0 0 0;
        line-height: 1.45;
      }}

      /* Animated glass KPI cards */
      @property --dl-count {{
        syntax: '<integer>';
        initial-value: 0;
        inherits: false;
      }}
      @keyframes dlCountUp {{
        from {{ --dl-count: 0; }}
        to {{ --dl-count: var(--dl-target); }}
      }}
      @keyframes dlFadeSlideUp {{
        from {{ opacity: 0; transform: translateY(8px); }}
        to {{ opacity: 1; transform: translateY(0); }}
      }}

      .dl-kpi-card {{
        background: var(--dl-glass);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid var(--dl-border);
        border-top: 3.5px solid var(--dl-kpi-accent, var(--dl-blue));
        border-radius: var(--dl-radius-md);
        padding: 1rem 1.15rem;
        box-shadow: var(--dl-shadow-md);
        animation: dlFadeSlideUp 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
        height: 100%;
      }}
      .dl-kpi-label {{
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--dl-text-muted);
        margin-bottom: 0.35rem;
      }}
      .dl-kpi-value {{
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        color: var(--dl-kpi-accent, var(--dl-text));
        line-height: 1.15;
        font-variant-numeric: tabular-nums;
      }}
      .dl-kpi-delta {{
        margin-top: 0.35rem;
        font-size: 0.78rem;
        font-weight: 500;
        color: var(--dl-text-sec);
      }}
      .dl-counter-int {{
        counter-reset: dlnum var(--dl-count);
        animation: dlCountUp 0.9s cubic-bezier(0.22, 1, 0.36, 1) forwards;
      }}
      .dl-counter-static {{
        animation: dlFadeSlideUp 0.55s ease-out both;
      }}

      /* Style native st.metric as matching glass cards */
      [data-testid="stMetric"] {{
        background: var(--dl-glass);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid var(--dl-border);
        border-radius: var(--dl-radius-md);
        padding: 0.9rem 1.05rem !important;
        box-shadow: var(--dl-shadow-sm);
      }}
      [data-testid="stMetricLabel"] {{
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        color: var(--dl-text-muted) !important;
      }}
      [data-testid="stMetricValue"] {{
        font-size: 1.55rem !important;
        font-weight: 800 !important;
        color: var(--dl-text) !important;
        font-variant-numeric: tabular-nums;
      }}

      /* Badges */
      .dl-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.22rem 0.68rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.01em;
        white-space: nowrap;
        line-height: 1.3;
      }}
      .dl-badge-dot {{
        width: 7px;
        height: 7px;
        border-radius: 50%;
        display: inline-block;
        flex-shrink: 0;
      }}

      /* Top-5 Risk province cards */
      .dl-kpi-grid-4 {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
        margin: 0.55rem 0 0.85rem 0;
      }}
      .dl-card-panel-head {{
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-bottom: 0.55rem;
      }}
      .dl-card-panel-title {{
        font-size: 1.02rem;
        font-weight: 800;
        color: var(--dl-text);
      }}
      .dl-card-panel-sub {{
        font-size: 0.78rem;
        font-weight: 600;
        color: var(--dl-text-muted);
      }}
      .dl-legend-bar {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: center;
        gap: 0.65rem 1.1rem;
        padding: 0.55rem 0.85rem;
        margin-top: 0.35rem;
        background: rgba(255, 255, 255, 0.76);
        border: 1px solid rgba(255, 255, 255, 0.9);
        border-radius: 12px;
        font-size: 0.78rem;
        font-weight: 600;
        color: var(--dl-text-sec);
      }}
      .dl-legend-item {{
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
      }}
      .dl-legend-swatch {{
        width: 12px;
        height: 12px;
        border-radius: 4px;
        display: inline-block;
        flex-shrink: 0;
      }}
      .dl-risk-card {{
        background: rgba(255, 255, 255, 0.82);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.9);
        border-left: 4px solid var(--dl-risk-accent, #DC2626);
        border-radius: 14px;
        padding: 0.78rem 0.95rem;
        margin-bottom: 0.6rem;
        box-shadow: var(--dl-shadow-sm);
        transition: transform 0.18s ease, box-shadow 0.18s ease;
      }}
      .dl-risk-card:hover {{
        transform: translateY(-1px);
        box-shadow: var(--dl-shadow-md);
      }}
      .dl-risk-top {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin-bottom: 0.35rem;
      }}
      .dl-risk-rank {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 24px;
        height: 24px;
        border-radius: 8px;
        background: var(--dl-risk-accent, #DC2626);
        color: #FFFFFF;
        font-size: 0.76rem;
        font-weight: 800;
        flex-shrink: 0;
      }}
      .dl-risk-prov {{
        font-weight: 700;
        font-size: 0.95rem;
        color: var(--dl-text);
      }}
      .dl-risk-spei {{
        font-size: 0.84rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
        color: var(--dl-risk-accent, #DC2626);
      }}
      .dl-risk-rec {{
        font-size: 0.8rem;
        color: var(--dl-text-sec);
        line-height: 1.42;
      }}

      /* Alert status cards */
      .dl-alert-card {{
        background: rgba(255, 255, 255, 0.84);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.9);
        border-left: 4.5px solid var(--dl-alert-accent, #0284C7);
        border-radius: 14px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 0.65rem;
        box-shadow: var(--dl-shadow-sm);
      }}
      .dl-kanban-head {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.6rem 0.85rem;
        border-radius: 12px;
        background: rgba(255, 255, 255, 0.82);
        border: 1px solid rgba(255, 255, 255, 0.92);
        border-top: 3.5px solid var(--dl-kb-color, #0284C7);
        margin-bottom: 0.65rem;
        box-shadow: var(--dl-shadow-sm);
      }}
      .dl-kanban-title {{
        font-size: 0.92rem;
        font-weight: 800;
        color: var(--dl-text);
      }}
      .dl-condition-tile {{
        background: rgba(255, 255, 255, 0.84);
        border: 2px solid rgba(15, 23, 42, 0.08);
        border-radius: 14px;
        padding: 0.7rem 0.85rem;
        margin-bottom: 0.35rem;
        min-height: 70px;
        transition: border-color 0.18s ease, box-shadow 0.18s ease;
      }}
      .dl-condition-tile.dl-selected {{
        border-color: var(--dl-tile-accent, #0284C7);
        background: rgba(255, 255, 255, 0.96);
        box-shadow: 0 0 0 2px rgba(2, 132, 199, 0.18);
      }}
      .dl-spread-track {{
        position: relative;
        height: 10px;
        border-radius: 999px;
        background: linear-gradient(90deg, #DC2626 0%, #EA580C 32%, #EAB308 55%, #16A34A 100%);
        margin: 0.6rem 0 0.45rem 0;
        opacity: 0.85;
      }}
      .dl-spread-range {{
        position: absolute;
        top: -3px;
        height: 16px;
        border-radius: 999px;
        background: rgba(15, 23, 42, 0.82);
        border: 2px solid #FFFFFF;
      }}

      /* Empty state */
      .dl-empty-state {{
        text-align: center;
        padding: 2rem 1.25rem;
        background: rgba(255, 255, 255, 0.68);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1.5px dashed rgba(2, 132, 199, 0.28);
        border-radius: var(--dl-radius-md);
        margin: 0.75rem 0;
      }}
      .dl-empty-icon {{
        font-size: 2rem;
        margin-bottom: 0.45rem;
      }}
      .dl-empty-title {{
        font-size: 1rem;
        font-weight: 700;
        color: var(--dl-text);
        margin-bottom: 0.25rem;
      }}
      .dl-empty-msg {{
        font-size: 0.88rem;
        color: var(--dl-text-muted);
        max-width: 480px;
        margin: 0 auto;
      }}

      /* Tabs, Expanders, DataFrames */
      [data-testid="stExpander"] {{
        background: var(--dl-glass);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid var(--dl-border) !important;
        border-radius: var(--dl-radius-md) !important;
        box-shadow: var(--dl-shadow-sm);
      }}
      [data-testid="stDataFrame"] {{
        background: rgba(255, 255, 255, 0.88);
        border-radius: 14px;
        padding: 0.25rem;
        box-shadow: var(--dl-shadow-sm);
        overflow-x: auto;
      }}
      button[data-baseweb="tab"] {{
        font-weight: 600 !important;
        border-radius: 10px 10px 0 0 !important;
      }}

      /* Responsive: Mobile (<= 768px) */
      @media (max-width: 768px) {{
        [data-testid="stMainBlockContainer"] {{
          padding: 1rem 0.75rem 2.2rem 0.75rem !important;
        }}
        .dl-kpi-grid-4 {{
          grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
          gap: 0.6rem !important;
        }}
        .dl-section-title {{
          font-size: 1.28rem !important;
        }}
        .dl-kpi-card {{
          padding: 0.8rem 0.9rem !important;
          backdrop-filter: blur(4px) !important;
          -webkit-backdrop-filter: blur(4px) !important;
        }}
        .dl-kpi-value {{
          font-size: 1.4rem !important;
        }}
        .dl-glass-card,
        .dl-risk-card,
        .dl-alert-card,
        [data-testid="stMetric"],
        [data-testid="stExpander"] {{
          backdrop-filter: blur(4px) !important;
          -webkit-backdrop-filter: blur(4px) !important;
        }}
        [data-testid="stMetricValue"] {{
          font-size: 1.25rem !important;
        }}
        /* Stack Streamlit columns cleanly on small screens */
        [data-testid="stHorizontalBlock"] {{
          flex-wrap: wrap !important;
          gap: 0.65rem !important;
        }}
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
          flex: 1 1 100% !important;
          width: 100% !important;
          min-width: 100% !important;
        }}
        /* Touch-friendly tap targets (>= 44px) */
        .stButton > button,
        [data-testid="stFormSubmitButton"] > button,
        [data-testid="stDownloadButton"] > button {{
          min-height: 46px !important;
          width: 100% !important;
          font-size: 0.96rem !important;
        }}
        [data-testid="stDataFrame"] {{
          overflow-x: auto !important;
          -webkit-overflow-scrolling: touch;
        }}
        /* Compact map height on mobile */
        .js-plotly-plot .plotly .main-svg {{
          max-height: 380px;
        }}
      }}

      /* Accessibility: Respect prefers-reduced-motion */
      @media (prefers-reduced-motion: reduce) {{
        *, *::before, *::after {{
          animation: none !important;
          animation-duration: 0.01ms !important;
          animation-iteration-count: 1 !important;
          transition: none !important;
          scroll-behavior: auto !important;
        }}
      }}
    </style>
    """


def inject_theme() -> None:
    """Inject the global DroughtLens CSS design system into the current Streamlit run."""
    st.markdown(get_theme_css(), unsafe_allow_html=True)
