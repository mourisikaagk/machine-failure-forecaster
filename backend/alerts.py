"""Configurable alert engine with deduplication for unchanged conditions."""
import numpy as np
import pandas as pd

from backend.database import db_session, utc_now_iso
from config import THRESHOLDS


def _fmt_ts(ts):
    if ts is None or pd.isna(ts):
        return ""
    return pd.to_datetime(ts).strftime("%Y-%m-%d %H:%M:%S")


def evaluate_machine_alerts(latest_row, dataset_id=None, thresholds=None):
    """Build alert candidates from the latest state of a machine/bearing."""
    thr = thresholds or THRESHOLDS
    mid = str(latest_row.get("machine_id", "unknown"))
    ts = _fmt_ts(latest_row.get("timestamp"))
    ts_bucket = ts[:13] if len(ts) >= 13 else ts  # hourly bucket prevents duplicate spam
    alerts = []

    prob = latest_row.get("failure_prob")
    if prob is not None and pd.notna(prob):
        p = float(prob)
        if p >= thr["prob_critical"]:
            alerts.append({
                "dedup_key": f"{dataset_id}:{mid}:failure_risk:Critical:{ts_bucket}",
                "machine_id": mid,
                "severity": "Critical",
                "alert_type": "failure_risk",
                "message": f"Critical failure probability ({p*100:.1f}%) detected within next 24 operating hours.",
                "recommended_action": "Schedule immediate shutdown inspection and verify bearing condition.",
                "metric_value": round(p * 100.0, 1),
                "threshold_value": round(thr["prob_critical"] * 100.0, 1),
                "data_timestamp": ts,
            })
        elif p >= thr["prob_warning"]:
            alerts.append({
                "dedup_key": f"{dataset_id}:{mid}:failure_risk:Warning:{ts_bucket}",
                "machine_id": mid,
                "severity": "Warning",
                "alert_type": "failure_risk",
                "message": f"Elevated failure probability ({p*100:.1f}%) approaching warning horizon.",
                "recommended_action": "Increase vibration monitoring frequency and prepare maintenance parts.",
                "metric_value": round(p * 100.0, 1),
                "threshold_value": round(thr["prob_warning"] * 100.0, 1),
                "data_timestamp": ts,
            })

    rul = latest_row.get("rul_hours")
    if rul is not None and pd.notna(rul):
        r = float(rul)
        if r <= thr["rul_critical_hours"]:
            alerts.append({
                "dedup_key": f"{dataset_id}:{mid}:low_rul:Critical:{ts_bucket}",
                "machine_id": mid,
                "severity": "Critical",
                "alert_type": "low_rul",
                "message": f"Very low estimated RUL ({r:.1f} operating hours remaining).",
                "recommended_action": "Plan urgent bearing replacement before unexpected failure.",
                "metric_value": round(r, 1),
                "threshold_value": thr["rul_critical_hours"],
                "data_timestamp": ts,
            })
        elif r <= thr["rul_warning_hours"]:
            alerts.append({
                "dedup_key": f"{dataset_id}:{mid}:low_rul:Warning:{ts_bucket}",
                "machine_id": mid,
                "severity": "Warning",
                "alert_type": "low_rul",
                "message": f"Low estimated RUL ({r:.1f} operating hours remaining).",
                "recommended_action": "Add bearing to next planned inspection window.",
                "metric_value": round(r, 1),
                "threshold_value": thr["rul_warning_hours"],
                "data_timestamp": ts,
            })

    hi = latest_row.get("health_index")
    if hi is not None and pd.notna(hi):
        h = float(hi)
        if h <= thr["hi_critical"]:
            alerts.append({
                "dedup_key": f"{dataset_id}:{mid}:health_degradation:Critical:{ts_bucket}",
                "machine_id": mid,
                "severity": "Critical",
                "alert_type": "health_degradation",
                "message": f"Severe vibration health degradation (Health Index {h:.1f}/100).",
                "recommended_action": "Inspect bearing housing, lubrication, and raceway spalling immediately.",
                "metric_value": round(h, 1),
                "threshold_value": thr["hi_critical"],
                "data_timestamp": ts,
            })
        elif h <= thr["hi_warning"]:
            alerts.append({
                "dedup_key": f"{dataset_id}:{mid}:health_degradation:Warning:{ts_bucket}",
                "machine_id": mid,
                "severity": "Warning",
                "alert_type": "health_degradation",
                "message": f"Moderate health index drop (Health Index {h:.1f}/100).",
                "recommended_action": "Review vibration trend and FFT fault-frequency peaks in Machine Replay.",
                "metric_value": round(h, 1),
                "threshold_value": thr["hi_warning"],
                "data_timestamp": ts,
            })

    abn = latest_row.get("abnormal_vibration", 0)
    rms_z = latest_row.get("rms_zscore")
    if int(abn or 0) == 1 and rms_z is not None and pd.notna(rms_z) and float(rms_z) >= thr["anomaly_z_threshold"]:
        zval = float(rms_z)
        sev = "Critical" if zval >= thr["anomaly_z_threshold"] * 1.8 else "Warning"
        alerts.append({
            "dedup_key": f"{dataset_id}:{mid}:abnormal_vibration:{sev}:{ts_bucket}",
            "machine_id": mid,
            "severity": sev,
            "alert_type": "abnormal_vibration",
            "message": f"Abnormal vibration spike detected (RMS {zval:+.1f}σ above healthy baseline).",
            "recommended_action": "Check alignment, mounting bolts, and transient shock loads.",
            "metric_value": round(zval, 2),
            "threshold_value": thr["anomaly_z_threshold"],
            "data_timestamp": ts,
        })

    return alerts


def sync_alerts_for_fleet(latest_rows_df, dataset_id=None, db_path=None):
    """Persist new alerts with strict deduplication on unchanged machine condition."""
    inserted = 0
    with db_session(db_path) as con:
        for _, row in latest_rows_df.iterrows():
            candidates = evaluate_machine_alerts(row, dataset_id=dataset_id)
            for a in candidates:
                # Also avoid duplicating exact same active alert_type + severity on same machine
                dup = con.execute("""
                    SELECT id FROM alerts
                    WHERE machine_id = ? AND alert_type = ? AND severity = ? AND acknowledged = 0
                    AND ABS(COALESCE(metric_value, 0) - COALESCE(?, 0)) < 0.5
                    LIMIT 1
                """, (a["machine_id"], a["alert_type"], a["severity"], a["metric_value"])).fetchone()
                if dup:
                    continue
                cur = con.execute("""
                    INSERT OR IGNORE INTO alerts
                    (dedup_key, dataset_id, machine_id, severity, alert_type, message,
                     recommended_action, metric_value, threshold_value, data_timestamp, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    a["dedup_key"], dataset_id, a["machine_id"], a["severity"], a["alert_type"],
                    a["message"], a["recommended_action"], a["metric_value"], a["threshold_value"],
                    a["data_timestamp"], utc_now_iso(),
                ))
                inserted += cur.rowcount
    return inserted


def get_alerts(limit=100, machine_id=None, severity=None, include_ack=True, read_state=None, search=None, db_path=None):
    clauses = []
    params = []
    if machine_id:
        clauses.append("machine_id = ?")
        params.append(str(machine_id))
    if severity and severity in ("Healthy", "Informational", "Warning", "Critical"):
        clauses.append("severity = ?")
        params.append(severity)
    if not include_ack:
        clauses.append("acknowledged = 0")
    if read_state == "unread":
        clauses.append("is_read = 0")
    elif read_state == "read":
        clauses.append("is_read = 1")
    if search:
        s = f"%{search.strip()}%"
        clauses.append("(machine_id LIKE ? OR message LIKE ? OR alert_type LIKE ?)")
        params.extend([s, s, s])
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(int(limit))
    with db_session(db_path) as con:
        rows = con.execute(f"SELECT * FROM alerts {where} ORDER BY id DESC LIMIT ?", params).fetchall()
        return [dict(r) for r in rows]


def get_unread_alert_count(db_path=None):
    with db_session(db_path) as con:
        return int(con.execute("SELECT COUNT(*) FROM alerts WHERE is_read = 0").fetchone()[0])


def mark_alert_read(alert_id, db_path=None):
    with db_session(db_path) as con:
        cur = con.execute("UPDATE alerts SET is_read = 1 WHERE id = ?", (int(alert_id),))
        return cur.rowcount > 0


def mark_all_alerts_read(db_path=None):
    with db_session(db_path) as con:
        cur = con.execute("UPDATE alerts SET is_read = 1 WHERE is_read = 0")
        return cur.rowcount


def acknowledge_alert(alert_id, db_path=None):
    with db_session(db_path) as con:
        cur = con.execute("UPDATE alerts SET acknowledged = 1, is_read = 1 WHERE id = ?", (int(alert_id),))
        return cur.rowcount > 0


def sync_system_alert(dataset_id, machine_id, alert_type, severity, message, recommended_action,
                      metric_value=None, threshold_value=None, db_path=None):
    """Persist deduplicated system-level alerts (e.g. model_drift, data_quality, overdue_inspection)."""
    if severity not in ("Healthy", "Informational", "Warning", "Critical"):
        severity = "Warning"
    dedup_key = f"{dataset_id}:{machine_id}:{alert_type}:{severity}"
    with db_session(db_path) as con:
        dup = con.execute(
            "SELECT id FROM alerts WHERE dedup_key = ? AND acknowledged = 0 LIMIT 1",
            (dedup_key,),
        ).fetchone()
        if dup:
            return 0
        cur = con.execute("""
            INSERT OR IGNORE INTO alerts
            (dedup_key, dataset_id, machine_id, severity, alert_type, message,
             recommended_action, metric_value, threshold_value, data_timestamp, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            dedup_key, dataset_id, str(machine_id), severity, alert_type,
            message, recommended_action, metric_value, threshold_value,
            utc_now_iso(), utc_now_iso(),
        ))
        return cur.rowcount
