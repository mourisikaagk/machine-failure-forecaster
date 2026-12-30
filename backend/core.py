"""Shared predictive maintenance utilities (preserved & extended from original core.py)."""
import numpy as np
import pandas as pd

from config import MISS_COST, PREDICTION_HORIZON_HOURS, SUSTAINED_CONSECUTIVE

H = pd.Timedelta(hours=PREDICTION_HORIZON_HOURS)


def sustained(df, flag, n=SUSTAINED_CONSECUTIVE, group_col="machine_id"):
    """Alert only after n consecutive warnings on the same machine/bearing."""
    if group_col not in df.columns and "machineID" in df.columns:
        group_col = "machineID"
    f = pd.Series(flag, index=df.index).astype(int)
    if group_col in df.columns:
        return (f.groupby(df[group_col]).transform(lambda x: x.rolling(n, min_periods=n).sum()) >= n).fillna(False)
    return (f.rolling(n, min_periods=n).sum() >= n).fillna(False)


def evaluate_cost(y_true, alert_flags, machine_ids=None, timestamps=None, miss_cost=MISS_COST):
    """Compute operational warning cost: missed failure events * miss_cost + false alarm days."""
    y_true = np.asarray(y_true).astype(int)
    alert_flags = np.asarray(alert_flags).astype(int)

    if machine_ids is not None and timestamps is not None:
        tmp = pd.DataFrame({
            "machine_id": machine_ids,
            "ts": pd.to_datetime(timestamps),
            "y": y_true,
            "a": alert_flags,
        })
        # Count failure runs (each failed machine-experiment that has at least one y==1 row)
        failed_machines = tmp.loc[tmp["y"] == 1, "machine_id"].unique().tolist()
        warned = 0
        for mid in failed_machines:
            sub = tmp[(tmp["machine_id"] == mid) & (tmp["y"] == 1)]
            if sub["a"].any():
                warned += 1
        failures = len(failed_machines)
        missed = failures - warned

        false_df = tmp[(tmp["a"] == 1) & (tmp["y"] == 0)].copy()
        false_df["day"] = false_df["ts"].dt.date
        false_days = int(false_df[["machine_id", "day"]].drop_duplicates().shape[0])
    else:
        failures = int(y_true.sum())
        warned = int(((y_true == 1) & (alert_flags == 1)).sum())
        missed = failures - warned
        false_days = int(((y_true == 0) & (alert_flags == 1)).sum())

    return {
        "failures": int(failures),
        "warned": int(warned),
        "missed": int(missed),
        "false_alarm_days": int(false_days),
        "cost": int(miss_cost * missed + false_days),
    }


def classify_status(prob, rul_hours=None, health_index=None, thresholds=None):
    """Classify machine status into Healthy, Warning, or Critical using documented thresholds."""
    from config import THRESHOLDS
    thr = thresholds or THRESHOLDS
    p = float(prob) if prob is not None and not np.isnan(prob) else 0.0
    rul_val = None if (rul_hours is None or (isinstance(rul_hours, float) and np.isnan(rul_hours))) else float(rul_hours)
    hi_val = None if (health_index is None or (isinstance(health_index, float) and np.isnan(health_index))) else float(health_index)

    if (
        p >= thr["prob_critical"]
        or (rul_val is not None and rul_val <= thr["rul_critical_hours"])
        or (hi_val is not None and hi_val <= thr["hi_critical"])
    ):
        return "Critical"
    if (
        p >= thr["prob_warning"]
        or (rul_val is not None and rul_val <= thr["rul_warning_hours"])
        or (hi_val is not None and hi_val <= thr["hi_warning"])
    ):
        return "Warning"
    return "Healthy"


def status_color(status):
    return {"Healthy": "#0f9d58", "Warning": "#d97706", "Critical": "#dc2626"}.get(status, "#64748b")
