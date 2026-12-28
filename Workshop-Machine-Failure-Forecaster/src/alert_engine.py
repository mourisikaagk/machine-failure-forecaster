"""Uncertainty-aware predictive maintenance alert engine.

Translates genuine model outputs and vibration indicators into auditable
decision-support alerts with four categories:
  - Normal
  - Monitor
  - Inspection recommended
  - High priority

Explicitly handles:
  - Human inspection override tracking (NFR-03)
  - Insufficient failure-history applicability limits (AT-02)
  - Feature-driver traceability (never equating association with causation)
  - Decision-support disclaimer (NFR-02)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ALERT_NORMAL = "Normal"
ALERT_MONITOR = "Monitor"
ALERT_INSPECTION = "Inspection recommended"
ALERT_HIGH = "High priority"

ACTION_MAP = {
    ALERT_NORMAL: "Continue routine condition monitoring at scheduled intervals.",
    ALERT_MONITOR: "Increase trend observation frequency and verify sensor mounting stability.",
    ALERT_INSPECTION: "Schedule targeted bearing vibration & lubrication inspection during next window.",
    ALERT_HIGH: "Prioritize immediate manual technician inspection and review shaft/bearing housing.",
}


@dataclass(frozen=True)
class AlertThresholds:
    normal_max: float = 0.25
    monitor_max: float = 0.50
    inspection_max: float = 0.75


def classify_alert_level(score: Optional[float], thresholds: AlertThresholds = AlertThresholds()) -> str:
    """Map a risk or normalized anomaly score in [0, 1] to an actionable alert tier."""
    if score is None or not np.isfinite(score):
        return ALERT_MONITOR
    if score < thresholds.normal_max:
        return ALERT_NORMAL
    if score < thresholds.monitor_max:
        return ALERT_MONITOR
    if score < thresholds.inspection_max:
        return ALERT_INSPECTION
    return ALERT_HIGH


def identify_contributing_factors(
    row: pd.Series,
    reference_medians: Dict[str, float],
    reference_iqrs: Dict[str, float],
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Identify the sensor features deviating most strongly above reference medians.

    NOTE: Deviation highlights statistical association with abnormal state;
    it does not prove physical root causation.
    """
    candidates = []
    for feat, med in reference_medians.items():
        if feat not in row.index:
            continue
        val = pd.to_numeric(row[feat], errors="coerce")
        if not np.isfinite(val):
            continue
        iqr = max(float(reference_iqrs.get(feat, 0.0)), 1e-6)
        z_robust = float((val - med) / iqr)
        candidates.append(
            {
                "feature": feat,
                "observed_value": round(float(val), 4),
                "reference_median": round(float(med), 4),
                "robust_deviation": round(z_robust, 2),
            }
        )
    candidates.sort(key=lambda d: abs(d["robust_deviation"]), reverse=True)
    return candidates[:top_k]


def evaluate_machine_applicability(
    has_failure_history: bool,
    n_training_failures: int,
    n_recordings_seen: int,
    min_recordings_warmup: int = 12,
) -> Dict[str, Any]:
    """Assess whether the system has sufficient evidence to produce a reliable estimate (AT-02)."""
    warnings: List[str] = []
    reliable = True

    if not has_failure_history or n_training_failures == 0:
        reliable = False
        warnings.append(
            "Insufficient failure history: no prior run-to-failure events exist for this machine. "
            "Supervised failure probabilities cannot be calibrated; report qualitative monitoring only."
        )
    elif n_training_failures < 5:
        warnings.append(
            f"Limited independent failure runs (n={n_training_failures} experiments). "
            "Cross-machine generalization uncertainty is high; treat scores as decision-support indicators."
        )

    if n_recordings_seen < min_recordings_warmup:
        reliable = False
        warnings.append(
            f"Short observation history ({n_recordings_seen} snapshots < {min_recordings_warmup} warmup minimum). "
            "Early-life baseline ratios are still stabilizing."
        )

    return {
        "reliable_probability_supported": reliable and has_failure_history and n_training_failures >= 1,
        "confidence_label": "Insufficient evidence" if not reliable else ("Low-Moderate (small N)" if n_training_failures < 5 else "Moderate"),
        "warnings": warnings,
    }


def generate_alerts_table(
    scored_df: pd.DataFrame,
    score_col: str,
    score_is_probability: bool,
    horizon_hours: float,
    reference_features: List[str],
    thresholds: AlertThresholds = AlertThresholds(),
    has_failure_history: bool = True,
    n_training_failures: int = 2,
    latest_only_per_experiment: bool = True,
) -> pd.DataFrame:
    """Build traceable maintenance alert records linked to actual timestamps and features."""
    if scored_df is None or scored_df.empty:
        return pd.DataFrame()

    # Compute healthy reference stats from early 20% of available data (never future-only leak)
    ref_medians: Dict[str, float] = {}
    ref_iqrs: Dict[str, float] = {}
    ref_parts = []
    for _, grp in scored_df.groupby("experiment_id"):
        g = grp.sort_values("timestamp")
        ref_parts.append(g.iloc[: max(int(len(g) * 0.2), 1)])
    ref_df = pd.concat(ref_parts, ignore_index=True)

    for col in reference_features:
        if col in ref_df.columns:
            vals = pd.to_numeric(ref_df[col], errors="coerce").dropna()
            if not vals.empty:
                ref_medians[col] = float(vals.median())
                q75, q25 = float(vals.quantile(0.75)), float(vals.quantile(0.25))
                ref_iqrs[col] = max(q75 - q25, float(vals.std()) * 0.5, 1e-6)

    target_df = scored_df.sort_values(["experiment_id", "timestamp"])
    if latest_only_per_experiment:
        target_df = target_df.groupby("experiment_id", as_index=False).tail(1)

    rows: List[Dict[str, Any]] = []
    for _, row in target_df.iterrows():
        exp_id = str(row["experiment_id"])
        exp_len = int((scored_df["experiment_id"] == exp_id).sum())
        applicability = evaluate_machine_applicability(
            has_failure_history=has_failure_history,
            n_training_failures=n_training_failures,
            n_recordings_seen=exp_len,
        )

        raw_score = pd.to_numeric(row.get(score_col), errors="coerce")
        score_val = float(raw_score) if np.isfinite(raw_score) else None

        if not applicability["reliable_probability_supported"] and score_is_probability:
            level = ALERT_MONITOR
            risk_display = "Insufficient evidence"
        else:
            level = classify_alert_level(score_val, thresholds)
            if score_val is None:
                risk_display = "Insufficient evidence"
            elif score_is_probability:
                risk_display = f"{score_val * 100:.1f}% est. risk"
            else:
                risk_display = f"{score_val:.3f} score (non-probabilistic)"

        factors = identify_contributing_factors(row, ref_medians, ref_iqrs, top_k=3)
        factor_text = "; ".join(
            f"{f['feature']}={f['observed_value']} (vs ref {f['reference_median']}, {f['robust_deviation']:+.1f}×IQR)"
            for f in factors
        )

        lead_time = row.get("lead_time_hours", None)
        rows.append(
            {
                "experiment_id": exp_id,
                "timestamp": str(row["timestamp"]),
                "alert_level": level,
                "score_value": round(score_val, 4) if score_val is not None else None,
                "risk_display": risk_display,
                "score_type": "Estimated probability" if score_is_probability else "Anomaly/Reference score",
                "prediction_horizon_hours": float(horizon_hours),
                "rms_max": round(float(row.get("rms_max", np.nan)), 4) if np.isfinite(pd.to_numeric(row.get("rms_max"), errors="coerce")) else None,
                "kurtosis_max": round(float(row.get("kurtosis_max", np.nan)), 4) if np.isfinite(pd.to_numeric(row.get("kurtosis_max"), errors="coerce")) else None,
                "crest_factor_max": round(float(row.get("crest_factor_max", np.nan)), 4) if np.isfinite(pd.to_numeric(row.get("crest_factor_max"), errors="coerce")) else None,
                "contributing_factors": factor_text,
                "confidence_label": applicability["confidence_label"],
                "data_quality_warnings": " | ".join(applicability["warnings"]),
                "warning_lead_time_hours": round(float(lead_time), 2) if (lead_time is not None and pd.notna(lead_time)) else None,
                "recommended_action": ACTION_MAP[level],
                "human_override_status": "Pending review (override permitted)",
            }
        )

    return pd.DataFrame(rows)
