"""Unit tests for src.failure_labeling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.failure_labeling import create_derived_failure_labels


def test_run_to_failure_labels_and_horizon_boundaries():
    ts = pd.date_range("2026-01-01 00:00:00", periods=10, freq="1h")
    df = pd.DataFrame({"experiment_id": ["SYNTH_RUN"] * 10, "timestamp": ts, "rms_max": np.linspace(0.1, 1.0, 10)})
    labeled = create_derived_failure_labels(df, horizons_hours=[1, 3, 6])

    # Endpoint is index 9 (09:00); time_to_endpoint = 9..0 hours
    assert np.isclose(labeled.loc[0, "time_to_endpoint_hours"], 9.0)
    assert np.isclose(labeled.loc[9, "time_to_endpoint_hours"], 0.0)
    assert labeled["label_at_risk_1h"].sum() == 2  # 08:00, 09:00
    assert labeled["label_at_risk_3h"].sum() == 4  # 06:00..09:00
    assert labeled["label_at_risk_6h"].sum() == 7  # 03:00..09:00
    assert (labeled["censoring_flag"] == 0).all()
    assert (labeled["label_source"] == "derived_from_documented_endpoint").all()


def test_right_censored_run_produces_nan_labels():
    ts = pd.date_range("2026-01-01 00:00:00", periods=5, freq="1h")
    df = pd.DataFrame({"experiment_id": ["CENSORED_RUN"] * 5, "timestamp": ts})
    labeled = create_derived_failure_labels(
        df,
        horizons_hours=[3],
        experiment_endpoint_types={"CENSORED_RUN": "right_censored"},
    )
    assert (labeled["censoring_flag"] == 1).all()
    assert labeled["label_at_risk_3h"].isna().all()


def test_post_failure_rows_excluded_from_labels():
    ts = pd.date_range("2026-01-01 00:00:00", periods=6, freq="1h")
    df = pd.DataFrame({"experiment_id": ["EXP_POST"] * 6, "timestamp": ts})
    # Endpoint is 03:00 -> 04:00 and 05:00 are post-failure
    labeled = create_derived_failure_labels(
        df,
        horizons_hours=[2],
        endpoint_overrides={"EXP_POST": pd.Timestamp("2026-01-01 03:00:00")},
    )
    assert labeled.loc[4, "is_post_failure"] is np.bool_(True)
    assert labeled.loc[5, "is_post_failure"] is np.bool_(True)
    assert np.isnan(labeled.loc[4, "label_at_risk_2h"])
    assert np.isnan(labeled.loc[5, "label_at_risk_2h"])
    assert labeled.loc[3, "label_at_risk_2h"] == 1.0
