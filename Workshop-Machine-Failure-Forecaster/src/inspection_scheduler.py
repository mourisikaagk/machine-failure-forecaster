"""Risk-prioritized maintenance inspection scheduler with capacity constraints.

NOTE ON ASSUMPTIONS:
The NASA IMS Bearing Dataset does NOT include real technician shifts, inspection
durations, or maintenance cost figures. All duration, capacity, and cost weights
are explicitly labeled HYPOTHETICAL PLANNING INPUTS adjustable by the user.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.alert_engine import ALERT_HIGH, ALERT_INSPECTION, ALERT_MONITOR, ALERT_NORMAL

PRIORITY_RANK = {
    ALERT_HIGH: 3,
    ALERT_INSPECTION: 2,
    ALERT_MONITOR: 1,
    ALERT_NORMAL: 0,
}

DEFAULT_DURATIONS = {
    ALERT_HIGH: 2.0,
    ALERT_INSPECTION: 1.5,
    ALERT_MONITOR: 0.75,
    ALERT_NORMAL: 0.0,
}


def build_inspection_schedule(
    alerts_df: pd.DataFrame,
    available_technician_hours: float = 6.0,
    duration_map: Optional[Dict[str, float]] = None,
    include_monitor: bool = True,
    false_alarm_cost_usd: float = 150.0,
    missed_event_cost_usd: float = 2500.0,
) -> Dict[str, Any]:
    """Allocate limited technician hours to highest-risk inspection tasks.

    Returns scheduled tasks, unscheduled backlog, capacity utilization, and
    missed-event trade-off estimates.
    """
    if available_technician_hours < 0:
        raise ValueError("available_technician_hours must be non-negative.")

    durations = dict(DEFAULT_DURATIONS)
    if duration_map:
        durations.update(duration_map)

    if alerts_df is None or alerts_df.empty:
        return {
            "scheduled": pd.DataFrame(),
            "unscheduled": pd.DataFrame(),
            "summary": {
                "available_hours": float(available_technician_hours),
                "allocated_hours": 0.0,
                "remaining_hours": float(available_technician_hours),
                "utilization_pct": 0.0,
                "total_candidate_tasks": 0,
                "scheduled_count": 0,
                "unscheduled_count": 0,
                "high_priority_unscheduled": 0,
                "expected_risk_covered": 0.0,
                "expected_risk_unscheduled": 0.0,
                "hypothetical_exposure_usd": 0.0,
                "planning_assumption_note": "Hypothetical durations and cost weights; NASA IMS lacks real labor/cost logs.",
            },
        }

    candidates = alerts_df.copy()
    allowed_levels = {ALERT_HIGH, ALERT_INSPECTION}
    if include_monitor:
        allowed_levels.add(ALERT_MONITOR)
    candidates = candidates[candidates["alert_level"].isin(allowed_levels)].copy()

    if candidates.empty:
        return {
            "scheduled": pd.DataFrame(),
            "unscheduled": pd.DataFrame(),
            "summary": {
                "available_hours": float(available_technician_hours),
                "allocated_hours": 0.0,
                "remaining_hours": float(available_technician_hours),
                "utilization_pct": 0.0,
                "total_candidate_tasks": 0,
                "scheduled_count": 0,
                "unscheduled_count": 0,
                "high_priority_unscheduled": 0,
                "expected_risk_covered": 0.0,
                "expected_risk_unscheduled": 0.0,
                "hypothetical_exposure_usd": 0.0,
                "planning_assumption_note": "Hypothetical durations and cost weights; NASA IMS lacks real labor/cost logs.",
            },
        }

    candidates["priority_rank"] = candidates["alert_level"].map(PRIORITY_RANK).fillna(0).astype(int)
    candidates["est_duration_hours_hypothetical"] = candidates["alert_level"].map(durations).fillna(1.0).astype(float)
    candidates["score_numeric"] = pd.to_numeric(candidates["score_value"], errors="coerce").fillna(0.0)
    # Risk-per-hour efficiency tie-breaker after priority tier and risk score
    candidates["risk_per_hour"] = candidates["score_numeric"] / np.maximum(
        candidates["est_duration_hours_hypothetical"], 0.25
    )

    candidates = candidates.sort_values(
        by=["priority_rank", "score_numeric", "risk_per_hour"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    remaining = float(available_technician_hours)
    scheduled_rows: List[Dict[str, Any]] = []
    unscheduled_rows: List[Dict[str, Any]] = []

    for _, row in candidates.iterrows():
        dur = float(row["est_duration_hours_hypothetical"])
        rec = row.to_dict()
        if dur <= remaining + 1e-9:
            rec["schedule_status"] = "Scheduled"
            rec["deferral_reason"] = ""
            scheduled_rows.append(rec)
            remaining = max(0.0, remaining - dur)
        else:
            rec["schedule_status"] = "Deferred (insufficient capacity)"
            rec["deferral_reason"] = f"Requires {dur:.2f} h; only {remaining:.2f} h remaining"
            unscheduled_rows.append(rec)

    sched_df = pd.DataFrame(scheduled_rows)
    unsched_df = pd.DataFrame(unscheduled_rows)

    allocated = float(available_technician_hours) - remaining
    util_pct = (100.0 * allocated / available_technician_hours) if available_technician_hours > 0 else 0.0

    cov_risk = float(sched_df["score_numeric"].sum()) if not sched_df.empty else 0.0
    uncov_risk = float(unsched_df["score_numeric"].sum()) if not unsched_df.empty else 0.0
    high_unsched = int((unsched_df["alert_level"] == ALERT_HIGH).sum()) if not unsched_df.empty else 0

    # Hypothetical cost trade-off indicator (for capacity sensitivity analysis only)
    expected_fa_cost = float((1.0 - sched_df["score_numeric"]).clip(lower=0.0).sum() * false_alarm_cost_usd) if not sched_df.empty else 0.0
    expected_miss_cost = float(unsched_df["score_numeric"].clip(lower=0.0).sum() * missed_event_cost_usd) if not unsched_df.empty else 0.0

    return {
        "scheduled": sched_df,
        "unscheduled": unsched_df,
        "summary": {
            "available_hours": round(float(available_technician_hours), 2),
            "allocated_hours": round(allocated, 2),
            "remaining_hours": round(remaining, 2),
            "utilization_pct": round(util_pct, 1),
            "total_candidate_tasks": int(len(candidates)),
            "scheduled_count": int(len(sched_df)),
            "unscheduled_count": int(len(unsched_df)),
            "high_priority_unscheduled": high_unsched,
            "expected_risk_covered": round(cov_risk, 3),
            "expected_risk_unscheduled": round(uncov_risk, 3),
            "hypothetical_fa_cost_usd": round(expected_fa_cost, 2),
            "hypothetical_missed_cost_usd": round(expected_miss_cost, 2),
            "hypothetical_exposure_usd": round(expected_fa_cost + expected_miss_cost, 2),
            "planning_assumption_note": (
                "Inspection durations, technician hours, and USD cost weights are hypothetical "
                "planning assumptions (not provided by NASA IMS)."
            ),
        },
    }


def analyze_capacity_tradeoff(
    alerts_df: pd.DataFrame,
    capacities_hours: List[float],
    duration_map: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """Evaluate missed-event trade-offs across multiple technician-hour budgets (AT-03)."""
    rows: List[Dict[str, Any]] = []
    for cap in capacities_hours:
        res = build_inspection_schedule(alerts_df, available_technician_hours=cap, duration_map=duration_map)
        s = res["summary"]
        rows.append(
            {
                "available_hours": s["available_hours"],
                "allocated_hours": s["allocated_hours"],
                "utilization_pct": s["utilization_pct"],
                "scheduled_count": s["scheduled_count"],
                "unscheduled_count": s["unscheduled_count"],
                "high_priority_unscheduled": s["high_priority_unscheduled"],
                "risk_covered": s["expected_risk_covered"],
                "risk_unscheduled": s["expected_risk_unscheduled"],
                "hypothetical_exposure_usd": s["hypothetical_exposure_usd"],
            }
        )
    return pd.DataFrame(rows)
