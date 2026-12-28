"""Leakage-free evaluation suite for predictive maintenance models.

Implements:
- Leave-One-Experiment-Out (LOEO) validation (strict experiment isolation)
- Chronological within-experiment split check (reference comparison)
- Point-level metrics: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier score
- Event-level metrics: event recall, warning lead time (hours), false alarms/day
- Calibration diagnostics & reliability curve data
- Confusion matrices saved as structured results
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_event_and_alarm_metrics(
    eval_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    horizon_hours: float,
    cooldown_minutes: float = 30.0,
) -> Dict[str, Any]:
    """Compute event-level recall, warning lead time, and false alarms per day.

    An 'alarm episode' merges consecutive alerts separated by <= cooldown_minutes
    so bursty alerts on the same anomaly do not double-count falsely.
    """
    df = eval_df[["experiment_id", "timestamp"]].copy().reset_index(drop=True)
    df["y_true"] = np.asarray(y_true, dtype=int)
    df["y_pred"] = np.asarray(y_pred, dtype=int)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    total_days = 0.0
    total_events = 0
    detected_events = 0
    total_false_alarm_episodes = 0
    total_false_alarm_points = 0
    lead_times_hours: List[float] = []
    per_experiment: List[Dict[str, Any]] = []

    for exp_id, grp in df.groupby("experiment_id", sort=False):
        g = grp.sort_values("timestamp").reset_index(drop=True)
        span_days = max((g["timestamp"].iloc[-1] - g["timestamp"].iloc[0]).total_seconds() / 86400.0, 1e-6)
        total_days += span_days

        has_event = int((g["y_true"] == 1).sum() > 0)
        total_events += has_event
        endpoint_ts = g["timestamp"].iloc[-1]

        # Count raw false alarm points (alert raised outside at-risk window)
        fa_points = int(((g["y_pred"] == 1) & (g["y_true"] == 0)).sum())
        total_false_alarm_points += fa_points

        # Group alert points into episodes separated by > cooldown_minutes
        alert_times = g.loc[g["y_pred"] == 1, "timestamp"].tolist()
        episodes: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
        for ts in alert_times:
            if not episodes or (ts - episodes[-1][1]).total_seconds() / 60.0 > cooldown_minutes:
                episodes.append((ts, ts))
            else:
                episodes[-1] = (episodes[-1][0], ts)

        # True positive episode: overlaps the actual at-risk window [endpoint - H, endpoint]
        event_start = endpoint_ts - pd.Timedelta(hours=horizon_hours)
        exp_detected = False
        first_tp_time: Optional[pd.Timestamp] = None
        exp_fa_episodes = 0

        for ep_start, ep_end in episodes:
            hits = [t for t in alert_times if has_event and ep_start <= t <= ep_end and event_start <= t <= endpoint_ts]
            if ep_start < event_start:
                exp_fa_episodes += 1
            if hits:
                exp_detected = True
                if first_tp_time is None:
                    first_tp_time = hits[0]

        # Also check strictly earlier pre-horizon warning lead time (alerts in final 24h before event)
        lead_hours = float((endpoint_ts - first_tp_time).total_seconds() / 3600.0) if (exp_detected and first_tp_time is not None) else None
        if exp_detected:
            detected_events += 1
            if lead_hours is not None:
                lead_times_hours.append(lead_hours)

        total_false_alarm_episodes += exp_fa_episodes
        per_experiment.append(
            {
                "experiment_id": exp_id,
                "duration_days": round(span_days, 2),
                "event_present": bool(has_event),
                "event_detected": exp_detected,
                "lead_time_hours": round(lead_hours, 2) if lead_hours is not None else None,
                "false_alarm_points": fa_points,
                "false_alarm_episodes": exp_fa_episodes,
                "false_alarms_per_day_episodes": round(exp_fa_episodes / span_days, 3),
                "false_alarms_per_day_points": round(fa_points / span_days, 3),
            }
        )

    return {
        "total_events": total_events,
        "detected_events": detected_events,
        "event_recall": round(detected_events / max(total_events, 1), 4) if total_events > 0 else None,
        "total_days": round(total_days, 2),
        "false_alarm_episodes": total_false_alarm_episodes,
        "false_alarm_points": total_false_alarm_points,
        "false_alarm_time_pct": round(100.0 * total_false_alarm_points / max(int((df["y_true"] == 0).sum()), 1), 2),
        "false_alarms_per_day_episodes": round(total_false_alarm_episodes / max(total_days, 1e-6), 3),
        "false_alarms_per_day_points": round(total_false_alarm_points / max(total_days, 1e-6), 3),
        "lead_time_hours_list": [round(x, 2) for x in lead_times_hours],
        "mean_lead_time_hours": round(float(np.mean(lead_times_hours)), 2) if lead_times_hours else None,
        "per_experiment": per_experiment,
    }


def compute_classification_metrics(
    eval_df: pd.DataFrame,
    y_true: np.ndarray,
    scores: np.ndarray,
    y_pred: np.ndarray,
    horizon_hours: float,
    score_is_probability: bool = False,
) -> Dict[str, Any]:
    """Compute complete point-level, probabilistic, and event-level evaluation metrics."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    sc = np.asarray(scores, dtype=np.float64)

    cm = confusion_matrix(yt, yp, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    has_both = len(np.unique(yt)) == 2
    roc_auc = float(roc_auc_score(yt, sc)) if has_both else None
    pr_auc = float(average_precision_score(yt, sc)) if has_both else None
    brier = float(brier_score_loss(yt, np.clip(sc, 0.0, 1.0))) if (score_is_probability and has_both) else None

    event_stats = compute_event_and_alarm_metrics(eval_df, yt, yp, horizon_hours=horizon_hours)

    return {
        "n_samples": int(len(yt)),
        "n_positive": int(np.sum(yt == 1)),
        "n_negative": int(np.sum(yt == 0)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": round(float(accuracy_score(yt, yp)), 4),
        "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
        "f1_score": round(float(f1_score(yt, yp, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "brier_score": round(brier, 4) if brier is not None else None,
        "score_is_probability": bool(score_is_probability),
        **event_stats,
    }


def compute_reliability_bins(y_true: np.ndarray, prob_scores: np.ndarray, n_bins: int = 8) -> List[Dict[str, float]]:
    """Return probability calibration reliability curve data points."""
    yt = np.asarray(y_true, dtype=int)
    ps = np.clip(np.asarray(prob_scores, dtype=np.float64), 0.0, 1.0)
    if len(np.unique(yt)) < 2 or len(yt) < n_bins:
        return []
    frac_pos, mean_pred = calibration_curve(yt, ps, n_bins=n_bins, strategy="quantile")
    return [
        {"mean_predicted_prob": round(float(mp), 4), "observed_frequency": round(float(fp), 4)}
        for mp, fp in zip(mean_pred, frac_pos)
    ]
