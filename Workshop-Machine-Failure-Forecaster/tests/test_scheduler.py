"""Unit tests for src.inspection_scheduler including AT-03 (reduced technician capacity)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.alert_engine import ALERT_HIGH, ALERT_INSPECTION, ALERT_MONITOR
from src.inspection_scheduler import analyze_capacity_tradeoff, build_inspection_schedule


def _make_alerts_fixture() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"experiment_id": "M1", "timestamp": "2026-01-01 06:00:00", "alert_level": ALERT_HIGH, "score_value": 0.92},
            {"experiment_id": "M2", "timestamp": "2026-01-01 06:00:00", "alert_level": ALERT_HIGH, "score_value": 0.81},
            {"experiment_id": "M3", "timestamp": "2026-01-01 06:00:00", "alert_level": ALERT_INSPECTION, "score_value": 0.64},
            {"experiment_id": "M4", "timestamp": "2026-01-01 06:00:00", "alert_level": ALERT_MONITOR, "score_value": 0.35},
        ]
    )


def test_negative_capacity_raises():
    with pytest.raises(ValueError, match="non-negative"):
        build_inspection_schedule(_make_alerts_fixture(), available_technician_hours=-1.0)


def test_at03_reduced_technician_capacity_shows_tradeoffs():
    """AT-03: Reducing technician hours defers lower-priority tasks and reports missed-event risk."""
    alerts = _make_alerts_fixture()
    full_cap = build_inspection_schedule(alerts, available_technician_hours=8.0)
    reduced_cap = build_inspection_schedule(alerts, available_technician_hours=2.5)

    assert full_cap["summary"]["unscheduled_count"] == 0
    assert full_cap["summary"]["high_priority_unscheduled"] == 0

    assert reduced_cap["summary"]["scheduled_count"] == 1
    assert reduced_cap["scheduled"].iloc[0]["experiment_id"] == "M1"
    assert reduced_cap["summary"]["unscheduled_count"] == 3
    assert reduced_cap["summary"]["high_priority_unscheduled"] == 1
    assert reduced_cap["summary"]["expected_risk_unscheduled"] > full_cap["summary"]["expected_risk_unscheduled"]

    tradeoff = analyze_capacity_tradeoff(alerts, [0.0, 2.0, 4.0, 6.25])
    assert len(tradeoff) == 4
    assert tradeoff.iloc[0]["risk_unscheduled"] > tradeoff.iloc[-1]["risk_unscheduled"]
