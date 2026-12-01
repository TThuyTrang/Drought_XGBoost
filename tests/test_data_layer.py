"""Unit tests for Step 1 data layer (provinces and forecasts)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
for _p in (str(ROOT_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from drought_prediction.data.forecasts import (
    FALLBACK_FORECAST_PATH,
    PRIMARY_FORECAST_PATH,
    build_metrics_dataframe,
    load_forecasts,
    load_metrics,
    normalize_forecasts,
    province_grid_counts,
    province_month_spei,
)
from drought_prediction.data.provinces import STANDARD_PROVINCES, normalize_province

CONCATENATED_PROVINCES = {
    "AnGiang": "An Giang",
    "BạcLiêu": "Bạc Liêu",
    "BếnTre": "Bến Tre",
    "CàMau": "Cà Mau",
    "CầnThơ": "Cần Thơ",
    "ĐồngTháp": "Đồng Tháp",
    "HậuGiang": "Hậu Giang",
    "KiênGiang": "Kiên Giang",
    "LongAn": "Long An",
    "SócTrăng": "Sóc Trăng",
    "TiềnGiang": "Tiền Giang",
    "TràVinh": "Trà Vinh",
    "VĩnhLong": "Vĩnh Long",
}


def test_standard_provinces_has_13_unique_names():
    assert len(STANDARD_PROVINCES) == 13
    assert len(set(STANDARD_PROVINCES)) == 13
    assert "Cà Mau" in STANDARD_PROVINCES


@pytest.mark.parametrize("raw,expected", list(CONCATENATED_PROVINCES.items()))
def test_normalize_province_concatenated_forms(raw: str, expected: str):
    assert normalize_province(raw) == expected


@pytest.mark.parametrize("canonical", STANDARD_PROVINCES)
def test_normalize_province_canonical_and_whitespace_forms(canonical: str):
    assert normalize_province(canonical) == canonical
    assert normalize_province(f"  {canonical.lower()}  ") == canonical
    assert normalize_province(f"  {canonical.replace(' ', '   ')} ") == canonical


@pytest.mark.parametrize(
    "invalid",
    [None, "", "   ", float("nan"), "Hà Nội", "TP. Hồ Chí Minh", "Ngoài ranh giới ĐBSCL", 123],
)
def test_normalize_province_returns_none_for_unknown(invalid):
    assert normalize_province(invalid) is None


def test_primary_and_fallback_csv_cover_all_13_standard_provinces():
    expected_set = set(STANDARD_PROVINCES)

    df_primary = load_forecasts(PRIMARY_FORECAST_PATH)
    assert not df_primary.empty
    assert df_primary["province"].isna().sum() == 0
    assert set(df_primary["province"].unique()) == expected_set
    assert df_primary["year_month"].str.match(r"^\d{4}-\d{2}$").all()

    df_fallback = load_forecasts(FALLBACK_FORECAST_PATH)
    assert not df_fallback.empty
    assert df_fallback["province"].isna().sum() == 0
    assert set(df_fallback["province"].unique()) == expected_set
    assert "weighted_ensemble" in df_fallback.columns


def test_load_forecasts_uses_fallback_when_primary_missing(tmp_path):
    missing_primary = tmp_path / "does_not_exist.csv"
    df = load_forecasts(primary_path=missing_primary, fallback_path=FALLBACK_FORECAST_PATH)
    assert len(df) == 15_648
    assert set(df["province"].unique()) == set(STANDARD_PROVINCES)


def test_province_month_spei_valid_and_future_months():
    df = load_forecasts()
    val_spaced = province_month_spei("Cà Mau", "2024-04", model="weighted_ensemble", df=df)
    val_concat = province_month_spei("CàMau", "2024-04", model="weighted_ensemble", df=df)

    assert isinstance(val_spaced, float)
    assert val_spaced == pytest.approx(val_concat)

    manual_mean = df.loc[
        (df["province"] == "Cà Mau") & (df["year_month"] == "2024-04"),
        "weighted_ensemble",
    ].mean()
    assert val_spaced == pytest.approx(float(manual_mean))

    assert isinstance(province_month_spei("Cà Mau", "2024-04", model="xgboost", df=df), float)
    assert province_month_spei("Cà Mau", "2026-03", model="weighted_ensemble", df=df) is None
    assert province_month_spei("Hà Nội", "2024-04", model="weighted_ensemble", df=df) is None


def test_province_grid_counts_sum_to_326_cells():
    df = load_forecasts()
    counts = province_grid_counts(df)
    assert len(counts) == 13
    assert set(counts["province"]) == set(STANDARD_PROVINCES)
    assert int(counts["grid_points"].sum()) == 326


def test_metrics_recall_is_ratio_in_zero_to_one():
    metrics = load_metrics()
    table = build_metrics_dataframe(metrics, region="mekong_delta_all")
    assert not table.empty
    assert "Recall hạn nặng" in table.columns
    assert ((table["Recall hạn nặng"] >= 0.0) & (table["Recall hạn nặng"] <= 1.0)).all()


def test_app_main_reexports_normalize_forecasts_and_r2_import_rule():
    from app.main import normalize_forecasts as reexported

    assert reexported is normalize_forecasts

    for folder in (ROOT_DIR / "app" / "views", ROOT_DIR / "app" / "ui"):
        for py_file in folder.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("app.main"):
                    pytest.fail(f"R2 violation: {py_file} imports from {node.module}")
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "app.main" or alias.name.startswith("app.main."):
                            pytest.fail(f"R2 violation: {py_file} imports {alias.name}")
