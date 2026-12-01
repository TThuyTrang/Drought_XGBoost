"""Streamlit cache wrappers for static CSV/JSON data and ML models (R8)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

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


@st.cache_resource(show_spinner="Đang nạp các mô hình dự báo (XGBoost, RF, LSTM)...")
def get_predictor_bundle() -> ModelBundle:
    """Load and cache the live predictor bundle (models + scaler + province baselines)."""
    return load_predictor_bundle()
