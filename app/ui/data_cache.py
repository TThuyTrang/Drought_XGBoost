"""Streamlit cache wrappers for static CSV/JSON/GeoJSON/Parquet files and ML models (R8)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from drought_prediction.data.boundaries import (
    generate_mekong_svg,
    load_mekong_geojson,
    load_monthly_lpa_deficit_table,
    load_southern_vietnam_context_geojson,
    svg_to_data_uri,
)
from drought_prediction.data.display_helpers import (
    compute_precip_soil_lag_correlations,
    extract_model_feature_importances,
)
from drought_prediction.data.forecasts import load_forecasts, load_metrics
from drought_prediction.inference.predictor import ModelBundle, load_predictor_bundle


@st.cache_data(show_spinner=False)
def get_forecasts() -> pd.DataFrame:
    """Load and cache normalized 2022–2025 forecast CSV."""
    return load_forecasts()


@st.cache_data(show_spinner=False)
def get_metrics() -> dict:
    """Load and cache upgraded model evaluation metrics JSON."""
    return load_metrics()


@st.cache_data(show_spinner=False)
def get_mekong_geojson() -> dict:
    """Load and cache the 13-province Mekong Delta GeoJSON FeatureCollection."""
    return load_mekong_geojson(forecasts_df=get_forecasts())


@st.cache_data(show_spinner=False)
def get_southern_vietnam_context_geojson() -> dict:
    """Load and cache neighboring Southern Vietnam provinces for map backdrop."""
    return load_southern_vietnam_context_geojson()


@st.cache_data(show_spinner=False)
def get_login_svg_data_uri() -> str | None:
    """Generate and cache the blurred 13-province Mekong Delta SVG data URI."""
    try:
        df = get_forecasts()
    except FileNotFoundError:
        df = None
    svg = generate_mekong_svg(forecasts_df=df)
    return svg_to_data_uri(svg)


@st.cache_data(show_spinner=False)
def get_lpa_deficit_table() -> pd.DataFrame:
    """Load and cache monthly precipitation % anomaly vs LPA from parquet."""
    try:
        df = get_forecasts()
    except FileNotFoundError:
        df = None
    return load_monthly_lpa_deficit_table(forecasts_df=df)


@st.cache_data(show_spinner=False)
def get_precip_soil_lag_correlations(province: str = "Toàn ĐBSCL") -> pd.DataFrame:
    """Load and cache lag 0/1/2 rainfall-deficit vs root-zone soil moisture correlations."""
    try:
        df = get_forecasts()
    except FileNotFoundError:
        df = None
    return compute_precip_soil_lag_correlations(forecasts_df=df, province=province)


@st.cache_resource(show_spinner="Đang nạp các mô hình dự báo (XGBoost, RF, LSTM)...")
def get_predictor_bundle() -> ModelBundle:
    """Load and cache the live predictor bundle (models + scaler + province baselines)."""
    return load_predictor_bundle()


@st.cache_data(show_spinner=False)
def get_feature_importances() -> pd.DataFrame:
    """Extract and cache feature importances from trained XGBoost & Random Forest files."""
    try:
        bundle = get_predictor_bundle()
    except FileNotFoundError:
        return pd.DataFrame(columns=["feature", "label", "XGBoost", "Random Forest"])
    return extract_model_feature_importances(bundle)
