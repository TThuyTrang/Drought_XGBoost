"""Unit tests for DroughtLens UI design system, XSS escaping, 13-province SVG, and severity tokens."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
for _p in (str(ROOT_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.ui.charts import build_choropleth_map, resolve_vietnam_map_style
from app.ui.components import (
    animated_counter,
    condition_selector_tile,
    empty_state,
    ensemble_result_hero_card,
    glass_card,
    kanban_alert_card,
    kpi_card,
    login_brand_header,
    login_demo_divider,
    role_badge,
    section_header,
    severity_badge,
    sidebar_profile_card,
    ssp_selector_card,
)
from app.ui.login import build_login_background_css
from app.ui.session import SESSION_USER_KEY
from app.ui.theme import (
    SEVERITY_COLORS,
    TESTED_STREAMLIT_VERSION,
    TOKENS,
    escape_html,
    get_theme_css,
    severity_color_for_spei,
)
from drought_prediction.auth.db import DB_PATH_ENV_VAR
from drought_prediction.auth.service import get_user_by_username
from drought_prediction.data.boundaries import (
    build_choropleth_province_df,
    generate_mekong_svg,
    load_mekong_geojson,
    select_top5_risk_provinces,
    svg_to_data_uri,
)
from drought_prediction.data.display_helpers import (
    count_field_reports_by_province_month,
    enrich_metrics_with_delta_rmse,
    group_alerts_by_status,
)
from drought_prediction.data.forecasts import filter_forecasts, load_forecasts
from drought_prediction.data.provinces import STANDARD_PROVINCES
from drought_prediction.services.alerts import create_alert
from scripts.seed_users import seed_users
from streamlit.testing.v1 import AppTest


def test_xss_escaping_across_theme_and_components():
    payload = '<script>alert("xss")</script>'
    escaped = escape_html(payload)
    assert "<script>" not in escaped
    assert "&lt;script&gt;" in escaped
    assert "&quot;xss&quot;" in escaped

    html_blocks = [
        glass_card(payload, payload, subtitle=payload, render=False),
        kpi_card(payload, payload, delta=payload, render=False),
        severity_badge(payload),
        role_badge(payload),
        section_header(payload, payload, eyebrow=payload, render=False),
        empty_state(payload, title=payload, render=False),
        animated_counter(12, suffix=payload),
        sidebar_profile_card(payload, payload, payload, payload, render=False),
        login_brand_header(payload, payload, render=False),
        login_demo_divider(payload, render=False),
        kanban_alert_card(
            {
                "province": payload,
                "month": "2025-12",
                "spei3": -1.6,
                "severity": payload,
                "status": "PUBLISHED",
                "source": "MANUAL",
                "note": payload,
                "updated_by": payload,
            },
            render=False,
        ),
        condition_selector_tile(payload, payload, "#16A34A", selected=True, render=False),
        ssp_selector_card(payload, payload, payload, "#DC2626", selected=True, render=False),
        ensemble_result_hero_card(payload, -1.2, payload, -15.0, 120.0, render=False),
    ]
    for block in html_blocks:
        assert "<script>" not in block, f"Unescaped <script> found in: {block}"
        assert "&lt;script&gt;" in block


def test_login_svg_contains_all_13_provinces_and_missing_file_fallback(tmp_path: Path):
    svg = generate_mekong_svg()
    assert svg is not None
    assert svg.startswith("<svg ")
    for prov in STANDARD_PROVINCES:
        assert f'data-province="{prov}"' in svg, f"Missing province in login SVG: {prov}"

    data_uri = svg_to_data_uri(svg)
    assert data_uri is not None
    assert data_uri.startswith("data:image/svg+xml;base64,")

    css_with_svg = build_login_background_css(data_uri)
    assert "data:image/svg+xml;base64," in css_with_svg

    # Missing GeoJSON file -> returns None cleanly (no exception) and CSS falls back to gradient
    missing_path = tmp_path / "does_not_exist.geojson"
    assert generate_mekong_svg(geojson_path=missing_path) is None

    css_fallback = build_login_background_css(None)
    assert TOKENS["bg_gradient"] in css_fallback
    assert "data:image/svg+xml" not in css_fallback


@pytest.mark.parametrize(
    ("spei", "expected_label", "expected_color"),
    [
        (-0.49, "Bình thường", SEVERITY_COLORS["Bình thường"]),
        (-0.5, "Hạn nhẹ", SEVERITY_COLORS["Hạn nhẹ"]),
        (-1.0, "Hạn nhẹ", SEVERITY_COLORS["Hạn nhẹ"]),
        (-1.01, "Hạn vừa", SEVERITY_COLORS["Hạn vừa"]),
        (-1.5, "Hạn vừa", SEVERITY_COLORS["Hạn vừa"]),
        (-1.51, "Hạn nặng đến cực đoan", SEVERITY_COLORS["Hạn nặng đến cực đoan"]),
        (None, "Không có dữ liệu", SEVERITY_COLORS["Không có dữ liệu"]),
        (float("nan"), "Không có dữ liệu", SEVERITY_COLORS["Không có dữ liệu"]),
    ],
)
def test_severity_color_boundaries_at_minus_05_10_15(
    spei: float | None,
    expected_label: str,
    expected_color: str,
):
    label, color = severity_color_for_spei(spei)
    assert label == expected_label
    assert color == expected_color


def test_geojson_13_provinces_and_choropleth_map_builder(monkeypatch):
    monkeypatch.delenv("VIETMAP_API_KEY", raising=False)
    monkeypatch.delenv("GOONG_API_KEY", raising=False)

    geojson = load_mekong_geojson()
    features = geojson.get("features") or []
    assert len(features) == len(STANDARD_PROVINCES)
    prov_set = {f["properties"]["province"] for f in features}
    assert prov_set == set(STANDARD_PROVINCES)

    df = load_forecasts()
    latest_m = str(df["year_month"].dropna().max())
    month_df = filter_forecasts(df, year_month=latest_m)
    choropleth_df = build_choropleth_province_df(month_df, model="weighted_ensemble")
    assert len(choropleth_df) == len(STANDARD_PROVINCES)

    fig = build_choropleth_map(choropleth_df, geojson)
    assert len(fig.data) >= 1
    assert fig.data[0].type == "choroplethmap"
    # Default uses pure Vietnamese administrative vector map (no foreign OSM tiles)
    assert fig.layout.map.style == "white-bg"
    assert "Việt Nam" in fig.layout.annotations[0].text

    # Supports VietMap and Goong Maps when Vietnamese provider API keys are configured
    monkeypatch.setenv("VIETMAP_API_KEY", "demo-vm-key")
    vm_style, vm_label = resolve_vietnam_map_style()
    assert "maps.vietmap.vn" in vm_style and "demo-vm-key" in vm_style
    assert "VietMap" in vm_label

    monkeypatch.delenv("VIETMAP_API_KEY", raising=False)
    monkeypatch.setenv("GOONG_API_KEY", "demo-goong-key")
    gg_style, gg_label = resolve_vietnam_map_style()
    assert "tiles.goong.io" in gg_style and "demo-goong-key" in gg_style
    assert "Goong" in gg_label


def test_theme_css_includes_inter_mobile_responsive_and_reduced_motion():
    css = get_theme_css()
    assert "Inter" in css
    assert "system-ui" in css
    assert "@media (max-width: 768px)" in css
    assert "prefers-reduced-motion: reduce" in css
    assert TESTED_STREAMLIT_VERSION


def test_select_top5_risk_provinces_sorted_ascending_and_deduplicated():
    import pandas as pd

    sample = pd.DataFrame(
        [
            {"province": "Cà Mau", "spei3": -1.8, "severity": "Hạn nặng đến cực đoan"},
            {"province": "CàMau", "spei3": -1.2, "severity": "Hạn vừa"},  # duplicate variant
            {"province": "Bạc Liêu", "spei3": -1.6, "severity": "Hạn nặng đến cực đoan"},
            {"province": "Sóc Trăng", "spei3": -1.4, "severity": "Hạn vừa"},
            {"province": "An Giang", "spei3": -0.3, "severity": "Bình thường"},
            {"province": "Kiên Giang", "spei3": -1.1, "severity": "Hạn vừa"},
            {"province": "Trà Vinh", "spei3": -0.9, "severity": "Hạn nhẹ"},
            {"province": "Bến Tre", "spei3": -0.6, "severity": "Hạn nhẹ"},
        ]
    )
    top5 = select_top5_risk_provinces(sample, limit=5)
    assert len(top5) == 5
    assert top5["rank"].tolist() == [1, 2, 3, 4, 5]
    # Strictly sorted ascending by SPEI-3 and zero duplicate provinces
    spei_vals = top5["spei3"].tolist()
    assert spei_vals == sorted(spei_vals)
    provs = top5["province"].tolist()
    assert len(provs) == len(set(provs))
    assert provs == ["Cà Mau", "Bạc Liêu", "Sóc Trăng", "Kiên Giang", "Trà Vinh"]
    assert top5.iloc[0]["spei3"] == pytest.approx(-1.8)


def test_group_alerts_by_status_into_three_kanban_buckets():
    alerts = [
        {"id": 1, "status": "NEW", "province": "Cà Mau"},
        {"id": 2, "status": "IN_REVIEW", "province": "An Giang"},
        {"id": 3, "status": "PUBLISHED", "province": "Bạc Liêu"},
        {"id": 4, "status": "NEW", "province": "Sóc Trăng"},
        {"id": 5, "status": "UNKNOWN", "province": "Long An"},
    ]
    grouped = group_alerts_by_status(alerts)
    assert [a["id"] for a in grouped["NEW"]] == [1, 4]
    assert [a["id"] for a in grouped["IN_REVIEW"]] == [2]
    assert [a["id"] for a in grouped["PUBLISHED"]] == [3]


def test_count_field_reports_by_province_month_normalizes_provinces():
    reports = [
        {"province": "Cà Mau", "month": "2024-04"},
        {"province": "CàMau", "month": "2024-04"},
        {"province": "Cà Mau", "month": "2024-05"},
        {"province": "AnGiang", "month": "2024-04"},
        {"province": "Hà Nội", "month": "2024-04"},  # non-Mekong ignored
    ]
    counts = count_field_reports_by_province_month(reports)
    assert counts[("Cà Mau", "2024-04")] == 2
    assert counts[("Cà Mau", "2024-05")] == 1
    assert counts[("An Giang", "2024-04")] == 1
    assert ("Hà Nội", "2024-04") not in counts


def test_enrich_metrics_with_delta_rmse():
    import pandas as pd

    df = pd.DataFrame(
        [
            {"Mô hình": "Weighted Ensemble", "RMSE": 0.42, "MAE": 0.31, "R²": 0.85, "Bias": 0.01, "Recall hạn nặng": 0.8},
            {"Mô hình": "XGBoost", "RMSE": 0.47, "MAE": 0.35, "R²": 0.81, "Bias": -0.02, "Recall hạn nặng": 0.72},
        ]
    )
    out = enrich_metrics_with_delta_rmse(df)
    assert list(out.columns) == ["Mô hình", "R²", "RMSE", "MAE", "Bias", "Delta RMSE", "Recall hạn nặng"]
    assert out.loc[0, "Delta RMSE"] == pytest.approx(0.0)
    assert out.loc[1, "Delta RMSE"] == pytest.approx(0.05)


def test_role_specific_layout_rules_for_alerts_and_field_reports(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "layout_role_check.db"
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(db_path))
    monkeypatch.setenv("DEMO_MODE", "0")
    seed_users(password="123456", db_path=db_path, demo_mode="1")

    admin = get_user_by_username("admin", db_path=db_path)
    camau = get_user_by_username("canbo_camau", db_path=db_path)
    angiang = get_user_by_username("canbo_angiang", db_path=db_path)
    nongdan = get_user_by_username("nongdan", db_path=db_path)
    assert all(u is not None for u in (admin, camau, angiang, nongdan))

    # Create 1 An Giang alert & 1 Cà Mau alert
    create_alert(angiang, province="An Giang", month="2024-04", spei3=-1.4, note="Phiếu AG", db_path=db_path)
    create_alert(camau, province="Cà Mau", month="2024-04", spei3=-1.6, note="Phiếu CM", db_path=db_path)

    # 1. canbo_camau on Alerts: NO province filter box, does NOT see An Giang alert
    at_cm = AppTest.from_file(str(ROOT_DIR / "app" / "views" / "alerts.py"), default_timeout=30)
    at_cm.session_state[SESSION_USER_KEY] = camau
    at_cm.run()
    assert not at_cm.exception
    assert not any(sb.key == "alerts_province_filter" for sb in at_cm.selectbox)
    assert len(at_cm.dataframe) == 1
    assert set(at_cm.dataframe[0].value["Tỉnh"].tolist()) == {"Cà Mau"}

    # 2. admin on Alerts: HAS province filter box with all 13 provinces and sees both alerts
    at_adm = AppTest.from_file(str(ROOT_DIR / "app" / "views" / "alerts.py"), default_timeout=30)
    at_adm.session_state[SESSION_USER_KEY] = admin
    at_adm.run()
    assert not at_adm.exception
    prov_filter = at_adm.selectbox(key="alerts_province_filter")
    assert len(prov_filter.options) == len(STANDARD_PROVINCES) + 1
    assert set(at_adm.dataframe[0].value["Tỉnh"].tolist()) == {"An Giang", "Cà Mau"}

    # 3. nongdan on Field Reports: NO Field Accuracy metrics at all (L5)
    at_nd = AppTest.from_file(str(ROOT_DIR / "app" / "views" / "field_reports.py"), default_timeout=30)
    at_nd.session_state[SESSION_USER_KEY] = nongdan
    at_nd.run()
    assert not at_nd.exception
    assert len(at_nd.metric) == 0
