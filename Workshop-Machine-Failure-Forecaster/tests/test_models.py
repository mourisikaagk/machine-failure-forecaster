"""Unit tests for models, persistence, and AT-02 (new machine without failure history)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.alert_engine import ALERT_MONITOR, evaluate_machine_applicability, generate_alerts_table
from src.anomaly_detection import VibrationAnomalyDetector
from src.baseline_model import UsageAgeBaseline
from src.classification_model import FailureRiskRandomForest
from src.model_manager import load_model_artifact, save_model_artifact


def _make_synthetic_fixture(n: int = 80) -> pd.DataFrame:
    """Isolated synthetic test fixture ONLY for verifying ML pipeline mechanics."""
    rng = np.random.default_rng(42)
    ts = pd.date_range("2026-01-01 00:00:00", periods=n, freq="1h")
    prog = np.linspace(0.0, 1.0, n)
    rms = 0.1 + 0.6 * (prog ** 3) + rng.normal(0, 0.01, n)
    kurt = 0.5 + 8.0 * (prog ** 4) + rng.normal(0, 0.1, n)
    y = (np.arange(n) >= n - 12).astype(float)
    return pd.DataFrame(
        {
            "experiment_id": ["SYNTH_FIXTURE"] * n,
            "timestamp": ts,
            "elapsed_active_hours": np.arange(n, dtype=float),
            "rms_max": rms,
            "kurtosis_max": kurt,
            "crest_factor_max": 3.0 + 4.0 * (prog ** 3),
            "label_at_risk_6h": y,
            "censoring_flag": np.zeros(n, dtype=int),
            "is_post_failure": np.zeros(n, dtype=bool),
        }
    )


def test_models_train_predict_and_persist(tmp_path: Path):
    df = _make_synthetic_fixture()

    base = UsageAgeBaseline().fit(df, target_col="label_at_risk_6h")
    scores_b = base.predict_score(df)
    assert scores_b.shape == (len(df),)
    assert (scores_b >= 0.0).all() and (scores_b <= 1.0).all()

    rf = FailureRiskRandomForest(n_estimators=30, max_depth=4, min_samples_leaf=2).fit(df, target_col="label_at_risk_6h")
    probs = rf.predict_proba(df)
    assert probs.shape == (len(df),)
    assert probs[-1] > probs[0]

    iso = VibrationAnomalyDetector(n_estimators=30).fit(df)
    anom = iso.anomaly_score_normalized(df)
    assert anom.shape == (len(df),)
    assert anom[-1] > anom[0]

    save_model_artifact(rf, "test_rf", {"fixture": True}, models_dir=tmp_path)
    loaded, meta = load_model_artifact("test_rf", models_dir=tmp_path)
    assert meta["fixture"] is True
    assert np.allclose(loaded.predict_proba(df), probs)


def test_prediction_input_validation_missing_feature():
    df = _make_synthetic_fixture()
    rf = FailureRiskRandomForest(n_estimators=20, min_samples_leaf=2).fit(df, target_col="label_at_risk_6h")
    with pytest.raises(ValueError, match="missing feature columns"):
        rf.predict_proba(df.drop(columns=["rms_max"]))


def test_at02_new_machine_without_failure_history():
    """AT-02: System states applicability limits instead of asserting false certainty."""
    app = evaluate_machine_applicability(
        has_failure_history=False,
        n_training_failures=0,
        n_recordings_seen=5,
        min_recordings_warmup=12,
    )
    assert app["reliable_probability_supported"] is False
    assert app["confidence_label"] == "Insufficient evidence"
    assert any("failure history" in w.lower() for w in app["warnings"])

    df = _make_synthetic_fixture(n=5)
    df["pred_prob"] = [0.8, 0.85, 0.9, 0.92, 0.95]
    alerts = generate_alerts_table(
        df,
        score_col="pred_prob",
        score_is_probability=True,
        horizon_hours=6.0,
        reference_features=["rms_max", "kurtosis_max"],
        has_failure_history=False,
        n_training_failures=0,
    )
    assert alerts.iloc[0]["risk_display"] == "Insufficient evidence"
    assert alerts.iloc[0]["alert_level"] == ALERT_MONITOR
    assert "failure history" in alerts.iloc[0]["data_quality_warnings"].lower()
