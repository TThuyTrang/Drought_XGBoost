import pytest

from drought_prediction.analytics.drought_classifier import classify_spei3
from drought_prediction.data_processing.data_loader import load_and_align_predictions
from drought_prediction.database.db_manager import DatabaseManager as DroughtDBManager


def test_xgboost_predictions_loading():
    df = load_and_align_predictions()
    assert not df.empty
    assert "spei3_xgb" in df.columns
    assert "spei3_actual" in df.columns
    assert not df["spei3_xgb"].isnull().all()


def test_drought_classification():
    assert classify_spei3(-2.5)[0] == "Hạn nặng đến cực đoan"
    assert classify_spei3(-1.7)[0] == "Hạn nặng đến cực đoan"
    assert classify_spei3(-1.2)[0] == "Hạn vừa"
    assert classify_spei3(-0.7)[0] == "Hạn nhẹ"
    assert classify_spei3(0.0)[0] == "Bình thường"


def test_database_operations(tmp_path):
    db_path = tmp_path / "test_drought.db"
    manager = DroughtDBManager(db_path=db_path)

    ok, _ = manager.create_alert(
        target_date="2025-01",
        province="AnGiang",
        avg_spei3=-1.25,
        severity_level="Hạn vừa",
        recommended_action="Áp dụng tưới tiết kiệm AWD.",
    )
    assert ok is True

    df = manager.get_alerts()
    assert len(df) == 1
    assert df.iloc[0]["province"] == "AnGiang"
    assert df.iloc[0]["severity_level"] == "Hạn vừa"
