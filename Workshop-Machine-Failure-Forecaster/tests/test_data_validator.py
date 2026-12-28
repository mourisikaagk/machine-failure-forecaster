"""Unit tests for src.data_validator and AT-01 maintenance reset boundary."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_validator import validate_experiment_timestamps, validate_recording_dataframe
from src.preprocessing import add_temporal_columns


def test_empty_dataframe_flagged_invalid():
    res = validate_recording_dataframe(pd.DataFrame())
    assert res["is_valid"] is False
    assert res["row_count"] == 0


def test_duplicate_timestamp_detected():
    df = pd.DataFrame(
        {
            "experiment_id": ["sim_exp", "sim_exp"],
            "timestamp": ["2026-01-01 00:00:00", "2026-01-01 00:00:00"],
            "rms_max": [0.1, 0.12],
        }
    )
    res = validate_recording_dataframe(df)
    assert res["is_valid"] is False
    assert res["duplicate_timestamps"] == 1


def test_invalid_timestamp_and_non_finite_values_detected():
    df = pd.DataFrame(
        {
            "experiment_id": ["sim_exp", "sim_exp"],
            "timestamp": ["2026-01-01 00:00:00", "INVALID_DATE"],
            "rms_max": [0.1, np.inf],
        }
    )
    res = validate_recording_dataframe(df)
    assert res["is_valid"] is False
    assert res["non_finite_values"] == 1
    assert any("Invalid timestamps" in msg for msg in res["issues"])


def test_timestamp_gap_detection():
    records = [
        {"timestamp": pd.Timestamp("2026-01-01 00:00:00")},
        {"timestamp": pd.Timestamp("2026-01-01 00:10:00")},
        {"timestamp": pd.Timestamp("2026-01-01 02:10:00")},  # 2-hour gap
    ]
    res = validate_experiment_timestamps(records, gap_threshold_minutes=30.0)
    assert res["gap_count"] == 1
    assert res["max_gap_hours"] == 2.0
    assert res["duplicate_timestamps"] == 0


def test_at01_maintenance_reset_boundary():
    """AT-01: Isolated synthetic software test fixture verifying reset-boundary handling.

    NASA IMS does NOT provide maintenance reset logs, so we verify reset-boundary
    logic strictly inside this isolated test fixture (never mixed with NASA training data).
    """
    timestamps = pd.date_range("2026-01-01 00:00:00", periods=10, freq="1h")
    df = pd.DataFrame(
        {
            "experiment_id": ["SYNTH_AT01_FIXTURE"] * 10,
            "timestamp": timestamps,
            "rms_max": [0.10, 0.15, 0.25, 0.40, 0.55, 0.11, 0.12, 0.14, 0.16, 0.19],
            "maintenance_event": [False, False, False, False, False, True, False, False, False, False],
        }
    )
    processed = add_temporal_columns(df, gap_threshold_minutes=90.0, reset_col="maintenance_event")

    # Before maintenance reset -> segment 0, elapsed climbs 0..4 h
    assert list(processed.loc[:4, "lifecycle_segment"]) == [0, 0, 0, 0, 0]
    assert np.isclose(processed.loc[4, "hours_since_reset"], 4.0)

    # At maintenance reset (index 5) -> segment increments to 1 and counter resets to 0.0 h
    assert list(processed.loc[5:, "lifecycle_segment"]) == [1, 1, 1, 1, 1]
    assert np.isclose(processed.loc[5, "hours_since_reset"], 0.0)
    assert np.isclose(processed.loc[9, "hours_since_reset"], 4.0)
    # Total experiment calendar elapsed still increases monotonically to 9.0 h
    assert np.isclose(processed.loc[9, "elapsed_calendar_hours"], 9.0)
