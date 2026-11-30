import numpy as np
import pytest

from drought_prediction.models.evaluate_models import compute_metrics
from drought_prediction.models.future_forecaster import (
    DEFAULT_MODEL_NAME,
    generate_future_forecasts,
    load_basin_gold_data,
    normalize_model_name,
    run_scenario_forecast,
)


def test_metrics_use_severe_drought_threshold_for_recall():
    metrics = compute_metrics(
        actual=np.array([-2.0, -1.6, -1.4, 0.0]),
        predicted=np.array([-1.4, -1.8, -1.7, 0.1]),
    )

    assert metrics["Extreme_Drought_Recall"] == pytest.approx(0.5)
    assert metrics["extreme_drought_count"] == 2
    assert metrics["Bias"] == pytest.approx(0.05)


def test_normalize_model_name_accepts_xgboost_only():
    assert normalize_model_name("xgboost") == DEFAULT_MODEL_NAME
    assert normalize_model_name("XGBoost v2") == DEFAULT_MODEL_NAME
    assert normalize_model_name("XGBoost Basin-Aware v2") == DEFAULT_MODEL_NAME
    with pytest.raises(ValueError):
        normalize_model_name("unsupported_model")


def test_multistep_and_what_if_scenario_forecast():
    gold = load_basin_gold_data()
    latest_ts = gold["valid_time"].max()
    latest_slice = gold[gold["valid_time"] == latest_ts].copy()

    scen = run_scenario_forecast(
        latest_slice,
        model_name="XGBoost Basin-Aware v2",
        upstream_precip_pct=-25.0,
        enso_oni_override=1.8,
        pet_pct=10.0,
    )
    assert len(scen) == len(latest_slice)
    assert (scen["model_name"] == DEFAULT_MODEL_NAME).all()
    assert np.isfinite(scen["pred_spei_3m"]).all()

    multi = generate_future_forecasts(gold_df=gold, months_ahead=3)
    assert set(multi["horizon_step"].unique()) == {1, 2, 3}
    assert len(multi) == 3 * len(latest_slice)
    assert np.isfinite(multi["pred_spei_3m"]).all()
