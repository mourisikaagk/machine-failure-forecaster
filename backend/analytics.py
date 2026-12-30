"""Advanced predictive maintenance analytics:
1. Transparent normalized Machine Risk Ranking
2. Digital Twin component-level health diagnostics
3. What-If Scenario Simulation (never mutates dataset!)
4. Maintenance Cost Analysis (user-configurable transparent estimates)
5. Model Drift Detection (PSI + mean/std shift + missing-value delta)
6. Unified Failure Event Timeline
7. Multi-Machine Side-by-Side Comparison
"""
import json
import numpy as np
import pandas as pd

from backend.core import classify_status, status_color
from backend.database import db_session, utc_now_iso
from backend.predictor import FEATURE_LABELS
from config import IMS_FAULT_FREQS_HZ, IMS_FEATURES_PATH, RUL_CAP_HOURS, THRESHOLDS

# Documented Risk Ranking weights (sum = 1.00)
RISK_WEIGHTS = {
    "failure_prob": 0.35,        # Predicted failure probability within horizon
    "rul_urgency": 0.25,         # Inverse normalized remaining useful life
    "health_degradation": 0.20,  # Composite health index loss (100 - HI)
    "abnormal_rate": 0.10,       # Recent abnormal vibration excursion frequency
    "alert_burden": 0.10,        # Active unacknowledged alert severity weight
}

DRIFT_MONITOR_FEATURES = [
    "rms", "std", "peak_to_peak", "crest_factor", "skewness", "kurtosis",
    "spectral_energy", "spectral_centroid_hz", "bpfo_amp", "bpfi_amp", "bsf_amp", "health_index",
]


def _num(v, default=0.0):
    if v is None or (isinstance(v, (float, np.floating)) and (np.isnan(v) or np.isinf(v))):
        return default
    return float(v)


def _round_or_none(v, d=2):
    if v is None or (isinstance(v, (float, np.floating)) and (np.isnan(v) or np.isinf(v))):
        return None
    return round(float(v), d)


# ------------------------------------------------------------------
# 1. Machine Risk Ranking
# ------------------------------------------------------------------
def compute_risk_ranking(machines, df, alerts, rul_cap=RUL_CAP_HOURS):
    """Rank machines using a transparent, normalized weighted composite risk score (0-100)."""
    alert_map = {}
    for a in alerts:
        if a.get("acknowledged"):
            continue
        mid = str(a["machine_id"])
        w = 25 if a["severity"] == "Critical" else (12 if a["severity"] == "Warning" else 2)
        alert_map[mid] = alert_map.get(mid, 0) + w

    abn_map = {}
    if df is not None and not df.empty and "abnormal_vibration" in df.columns:
        for mid, g in df.groupby("machine_id", sort=False):
            tail = g.tail(min(60, len(g)))
            abn_map[str(mid)] = float(tail["abnormal_vibration"].fillna(0).mean()) * 100.0

    ranked = []
    for m in machines:
        mid = m["machine_id"]
        prob_score = np.clip(_num(m.get("failure_prob"), 0.0) * 100.0, 0.0, 100.0)
        rul_val = m.get("rul_hours")
        rul_urgency = np.clip((1.0 - _num(rul_val, rul_cap) / max(rul_cap, 1.0)) * 100.0, 0.0, 100.0) if rul_val is not None else 0.0
        hi_val = m.get("health_index")
        deg_score = np.clip(100.0 - _num(hi_val, 100.0), 0.0, 100.0) if hi_val is not None else 0.0
        abn_score = np.clip(abn_map.get(mid, 0.0), 0.0, 100.0)
        alert_score = np.clip(alert_map.get(mid, 0.0), 0.0, 100.0)

        components = {
            "Failure Probability": round(RISK_WEIGHTS["failure_prob"] * prob_score, 1),
            "RUL Urgency": round(RISK_WEIGHTS["rul_urgency"] * rul_urgency, 1),
            "Health Degradation": round(RISK_WEIGHTS["health_degradation"] * deg_score, 1),
            "Recent Anomalies": round(RISK_WEIGHTS["abnormal_rate"] * abn_score, 1),
            "Open Alert Burden": round(RISK_WEIGHTS["alert_burden"] * alert_score, 1),
        }
        total = round(sum(components.values()), 1)
        main_contrib = max(components.items(), key=lambda kv: kv[1])[0]

        if total >= 65 or m["status"] == "Critical":
            category = "Critical"
            rec = "Immediate shutdown inspection & bearing replacement preparation"
        elif total >= 38 or m["status"] == "Warning":
            category = "High" if total >= 50 else "Warning"
            rec = "Prioritize scheduled vibration check & inspect fault frequencies"
        else:
            category = "Healthy"
            rec = "Continue routine condition monitoring"

        ranked.append({
            "machine_id": mid,
            "machine_label": m.get("machine_label", mid),
            "experiment": m.get("experiment", ""),
            "risk_score": total,
            "risk_category": category,
            "status": m["status"],
            "failure_prob_pct": m.get("failure_prob_pct"),
            "rul_hours": m.get("rul_hours"),
            "health_index": m.get("health_index"),
            "recent_anomaly_pct": round(abn_score, 1),
            "open_alert_weight": alert_map.get(mid, 0),
            "main_contributor": main_contrib,
            "components": components,
            "recommended_action": rec,
        })

    ranked.sort(key=lambda x: (-x["risk_score"], -(x["failure_prob_pct"] or 0.0), (x["rul_hours"] if x["rul_hours"] is not None else 9999)))
    for idx, item in enumerate(ranked, start=1):
        item["rank"] = idx

    return {
        "weights": RISK_WEIGHTS,
        "formula_note": (
            "Normalized Risk Score (0-100) = 35% Failure Probability + 25% RUL Urgency (1 - RUL/120h) "
            "+ 20% Health Degradation (100 - HI) + 10% Recent Abnormal Spike Rate + 10% Active Alert Burden."
        ),
        "rankings": ranked,
    }


# ------------------------------------------------------------------
# 2. Digital Twin Component Diagnostics
# ------------------------------------------------------------------
def build_digital_twin_state(latest_row, baseline_stats=None):
    """Map real bearing sensor indicators onto interactive digital-twin components."""
    def z_severity(val, base_mean, base_std):
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return "Unavailable", 0.0, None
        z = (float(val) - float(base_mean)) / max(float(base_std), 1e-6)
        if z >= 4.0:
            return "Critical", round(z, 2), round(float(val), 5)
        if z >= 2.0:
            return "Warning", round(z, 2), round(float(val), 5)
        return "Healthy", round(z, 2), round(float(val), 5)

    def get_stat(col, fallback_m, fallback_s):
        if baseline_stats and col in baseline_stats:
            return baseline_stats[col]["mean"], baseline_stats[col]["std"]
        return fallback_m, fallback_s

    bpfo_m, bpfo_s = get_stat("bpfo_amp", 0.002, 0.001)
    bpfi_m, bpfi_s = get_stat("bpfi_amp", 0.002, 0.001)
    bsf_m, bsf_s = get_stat("bsf_amp", 0.002, 0.001)
    ftf_m, ftf_s = get_stat("ftf_amp", 0.002, 0.001)
    rms_m, rms_s = get_stat("rms", 0.08, 0.02)

    or_st, or_z, or_v = z_severity(latest_row.get("bpfo_amp"), bpfo_m, bpfo_s)
    ir_st, ir_z, ir_v = z_severity(latest_row.get("bpfi_amp"), bpfi_m, bpfi_s)
    re_st, re_z, re_v = z_severity(latest_row.get("bsf_amp"), bsf_m, bsf_s)
    cg_st, cg_z, cg_v = z_severity(latest_row.get("ftf_amp"), ftf_m, ftf_s)
    hs_st, hs_z, hs_v = z_severity(latest_row.get("rms"), rms_m, rms_s)

    overall_st = str(latest_row.get("status") or "Healthy")
    has_fft = pd.notna(latest_row.get("spectral_energy"))

    components = [
        {
            "id": "outer_race",
            "name": "Outer Race",
            "status": or_st if has_fft else overall_st,
            "indicator": f"BPFO ({IMS_FAULT_FREQS_HZ['BPFO']} Hz)",
            "value": or_v,
            "z_score": or_z if has_fft else None,
            "description": "Stationary raceway loaded under radial force; elevated BPFO envelope energy indicates outer-race spalling or flaking.",
            "action": "Inspect outer race contact zone for pitting or lubrication starvation." if or_st != "Healthy" else "Normal outer-race envelope energy.",
        },
        {
            "id": "inner_race",
            "name": "Inner Race",
            "status": ir_st if has_fft else overall_st,
            "indicator": f"BPFI ({IMS_FAULT_FREQS_HZ['BPFI']} Hz)",
            "value": ir_v,
            "z_score": ir_z if has_fft else None,
            "description": "Rotating raceway mounted on the shaft; high BPFI sidebands signify inner-race wear or fatigue crack progression.",
            "action": "Check shaft fit, thermal expansion clearance, and inner-race flaking." if ir_st != "Healthy" else "Normal inner-race envelope energy.",
        },
        {
            "id": "rollers",
            "name": "Rolling Elements",
            "status": re_st if has_fft else overall_st,
            "indicator": f"BSF ({IMS_FAULT_FREQS_HZ['BSF']} Hz)",
            "value": re_v,
            "z_score": re_z if has_fft else None,
            "description": "Double-row roller set transmitting load between races; rising BSF amplitude indicates roller flat spots or scoring.",
            "action": "Inspect rollers for debris indentation or spalling and verify oil filtration." if re_st != "Healthy" else "Normal roller-pass envelope energy.",
        },
        {
            "id": "cage",
            "name": "Bearing Cage / Shaft",
            "status": cg_st if has_fft else "Healthy",
            "indicator": f"FTF ({IMS_FAULT_FREQS_HZ['FTF']} Hz)",
            "value": cg_v,
            "z_score": cg_z if has_fft else None,
            "description": "Tracks fundamental train frequency linked to cage spacing, looseness, and shaft speed modulation at 2000 RPM.",
            "action": "Inspect cage integrity, belt coupling, and shaft alignment." if cg_st != "Healthy" else "Normal cage/shaft modulation.",
        },
        {
            "id": "housing",
            "name": "Housing & Accelerometer",
            "status": hs_st,
            "indicator": "Overall RMS Vibration",
            "value": hs_v,
            "z_score": hs_z,
            "description": "Mounted PCB 353B33 accelerometer housing capturing overall broadband structural vibration.",
            "action": "Verify mounting bolt torque, structural stiffness, and check adjacent bearings for cross-talk." if hs_st != "Healthy" else "Overall housing vibration within baseline.",
        },
    ]

    return {
        "machine_id": str(latest_row.get("machine_id")),
        "overall_status": overall_st,
        "overall_color": status_color(overall_st),
        "health_index": _round_or_none(latest_row.get("health_index"), 1),
        "failure_prob_pct": _round_or_none(_num(latest_row.get("failure_prob"), 0.0) * 100.0, 1) if pd.notna(latest_row.get("failure_prob")) else None,
        "rul_hours": _round_or_none(latest_row.get("rul_hours"), 1),
        "axes_available": str(latest_row.get("axes_available") or "Single axis"),
        "defect_type": str(latest_row.get("defect_type") or "Unknown"),
        "rpm": _round_or_none(latest_row.get("rpm"), 0),
        "radial_load_lbs": _round_or_none(latest_row.get("radial_load_lbs"), 0),
        "has_fft": bool(has_fft),
        "disclaimer": "Digital Representation Only — driven by historical/uploaded vibration features. Not connected to live physical machine hardware.",
        "components": components,
    }


# ------------------------------------------------------------------
# 3. What-If Scenario Simulation (Read-Only on Cloned Row!)
# ------------------------------------------------------------------
def run_what_if_simulation(latest_row, engine, params, db_path=None, save_record=True):
    """Run simplified what-if scenario analysis using the trained models without modifying dataset rows."""
    delay_hours = float(np.clip(float(params.get("delay_hours", 0)), 0, 168))
    vib_pct_change = float(np.clip(float(params.get("vibration_change_pct", 0)), -50, 200))
    load_pct_change = float(np.clip(float(params.get("load_change_pct", 0)), -40, 80))
    perform_maintenance = bool(params.get("perform_maintenance", False))

    base_prob = _num(latest_row.get("failure_prob"), 0.0)
    base_rul = _num(latest_row.get("rul_hours"), engine.rul_cap_hours)
    base_hi = _num(latest_row.get("health_index"), 80.0)
    base_rms = _num(latest_row.get("rms"), 0.08)

    sim_row = latest_row.copy()

    if perform_maintenance:
        # Simplified post-maintenance reset toward healthy baseline statistics
        stats = engine.clf_bundle.get("baseline_stats", {}) if engine.clf_bundle else {}
        for col, st in stats.items():
            if col in sim_row.index:
                sim_row[col] = st["mean"]
        if "rms_ratio_smooth" in sim_row.index:
            sim_row["rms_ratio_smooth"] = 1.0
        if "rms_baseline_ratio" in sim_row.index:
            sim_row["rms_baseline_ratio"] = 1.0
        if "peak_to_peak_baseline_ratio" in sim_row.index:
            sim_row["peak_to_peak_baseline_ratio"] = 1.0
        if "spectral_energy_baseline_ratio" in sim_row.index:
            sim_row["spectral_energy_baseline_ratio"] = 1.0
        if "rms_zscore" in sim_row.index:
            sim_row["rms_zscore"] = 0.0
        if "kurtosis_zscore" in sim_row.index:
            sim_row["kurtosis_zscore"] = 0.0
        if "peak_to_peak_zscore" in sim_row.index:
            sim_row["peak_to_peak_zscore"] = 0.0
        if "health_index" in sim_row.index:
            sim_row["health_index"] = 96.0
        scenario_summary = "Simulated bearing replacement / full preventive maintenance resetting indicators toward healthy baseline."
    else:
        # Apply vibration multiplier & proportional fatigue load factor (ISO L10 bearing life intuition: L ~ (1/load)^3)
        vib_mult = 1.0 + vib_pct_change / 100.0
        load_mult = 1.0 + load_pct_change / 100.0
        # Delay drift compounds along recent positive RMS rate of change (conservative floor when flat)
        roc = max(_num(latest_row.get("rms_roc_1h"), 0.0), base_rms * 0.0025 if delay_hours > 0 else 0.0)
        delay_add_rms = roc * delay_hours * (load_mult ** 1.5)
        eff_rms_mult = max(0.3, (base_rms * vib_mult + delay_add_rms) / max(base_rms, 1e-9))

        for col in ("rms", "rms_roll6", "rms_roll18", "rms_roll36", "std", "peak", "peak_to_peak",
                    "rms_baseline_ratio", "rms_ratio_smooth", "peak_to_peak_baseline_ratio", "p2p_roll6"):
            if col in sim_row.index and pd.notna(sim_row[col]):
                sim_row[col] = float(sim_row[col]) * eff_rms_mult

        for col in ("variance", "spectral_energy", "spectral_energy_roll6", "spectral_energy_baseline_ratio"):
            if col in sim_row.index and pd.notna(sim_row[col]):
                sim_row[col] = float(sim_row[col]) * (eff_rms_mult ** 2)

        for col in ("bpfo_amp", "bpfi_amp", "bsf_amp", "ftf_amp"):
            if col in sim_row.index and pd.notna(sim_row[col]):
                sim_row[col] = float(sim_row[col]) * eff_rms_mult

        if "rms_zscore" in sim_row.index and pd.notna(sim_row["rms_zscore"]):
            sim_row["rms_zscore"] = float(np.clip(float(sim_row["rms_zscore"]) + (eff_rms_mult - 1.0) * 6.0, -5, 50))
        if "health_index" in sim_row.index and pd.notna(sim_row["health_index"]):
            sim_hi_drop = max(0.0, (eff_rms_mult - 1.0) * 42.0) if eff_rms_mult >= 1.0 else (eff_rms_mult - 1.0) * 35.0
            sim_row["health_index"] = float(np.clip(base_hi - sim_hi_drop, 0.0, 100.0))

        scenario_summary = (
            f"Simulated {delay_hours:.0f}h inspection delay, {vib_pct_change:+.0f}% vibration perturbation, "
            f"and {load_pct_change:+.0f}% radial load shift (simplified model extrapolation)."
        )

    sim_df = pd.DataFrame([sim_row])
    scored_sim = engine.score_dataframe(sim_df, use_oof_if_present=False).iloc[0]
    sim_prob = _num(scored_sim.get("failure_prob"), base_prob)
    sim_rul = _num(scored_sim.get("rul_hours"), base_rul)

    # Adjust RUL explicitly for delay hours & load factor (ISO L10 cubic trend approximation) if not resetting
    if not perform_maintenance:
        load_life_factor = (1.0 / max(1.0 + load_pct_change / 100.0, 0.5)) ** 1.5
        sim_rul = float(np.clip(min(sim_rul, max(0.0, base_rul - delay_hours)) * load_life_factor, 0.0, engine.rul_cap_hours))
        if delay_hours > 0 and sim_rul <= 12.0:
            sim_prob = max(sim_prob, 0.78)
    else:
        sim_rul = float(engine.rul_cap_hours)
        sim_prob = min(sim_prob, 0.08)

    sim_hi = _num(sim_row.get("health_index"), base_hi)
    sim_status = classify_status(sim_prob, sim_rul, sim_hi, THRESHOLDS)
    base_status = str(latest_row.get("status") or classify_status(base_prob, base_rul, base_hi, THRESHOLDS))

    result = {
        "machine_id": str(latest_row.get("machine_id")),
        "scenario_name": str(params.get("scenario_name") or ("Preventive Maintenance Now" if perform_maintenance else f"Delay {delay_hours:.0f}h / Vib {vib_pct_change:+.0f}%"))[:80],
        "parameters": {
            "delay_hours": delay_hours,
            "vibration_change_pct": vib_pct_change,
            "load_change_pct": load_pct_change,
            "perform_maintenance": perform_maintenance,
        },
        "baseline": {
            "failure_prob_pct": round(base_prob * 100.0, 1),
            "rul_hours": round(base_rul, 1),
            "health_index": round(base_hi, 1),
            "rms": round(base_rms, 5),
            "status": base_status,
        },
        "simulated": {
            "failure_prob_pct": round(sim_prob * 100.0, 1),
            "rul_hours": round(sim_rul, 1),
            "health_index": round(sim_hi, 1),
            "rms": round(_num(sim_row.get("rms"), base_rms), 5),
            "status": sim_status,
        },
        "deltas": {
            "failure_prob_pct": round((sim_prob - base_prob) * 100.0, 1),
            "rul_hours": round(sim_rul - base_rul, 1),
            "health_index": round(sim_hi - base_hi, 1),
        },
        "summary": scenario_summary,
        "disclaimer": (
            "Simplified Scenario Simulation: Perturbing isolated vibration/load inputs illustrates directional model sensitivity "
            "and does NOT constitute a guaranteed physical future forecast. Original dataset observations remain untouched."
        ),
    }

    if save_record and db_path:
        with db_session(db_path) as con:
            con.execute("""
                INSERT INTO scenario_simulations (machine_id, scenario_name, params_json, baseline_json, simulated_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                result["machine_id"], result["scenario_name"],
                json.dumps(result["parameters"]), json.dumps(result["baseline"]),
                json.dumps(result["simulated"]), utc_now_iso(),
            ))
    return result


def list_saved_scenarios(machine_id=None, limit=30, db_path=None):
    with db_session(db_path) as con:
        if machine_id:
            rows = con.execute(
                "SELECT * FROM scenario_simulations WHERE machine_id = ? ORDER BY id DESC LIMIT ?",
                (str(machine_id), int(limit)),
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT * FROM scenario_simulations ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        out = []
        for r in rows:
            out.append({
                "id": r["id"],
                "machine_id": r["machine_id"],
                "scenario_name": r["scenario_name"],
                "parameters": json.loads(r["params_json"]),
                "baseline": json.loads(r["baseline_json"]),
                "simulated": json.loads(r["simulated_json"]),
                "created_at": r["created_at"],
            })
        return out


def rename_scenario(scenario_id, new_name, db_path=None):
    name = str(new_name or "").strip()[:80]
    if not name:
        raise ValueError("Scenario name cannot be empty.")
    with db_session(db_path) as con:
        cur = con.execute("UPDATE scenario_simulations SET scenario_name = ? WHERE id = ?", (name, int(scenario_id)))
        return cur.rowcount > 0


def delete_scenario(scenario_id, db_path=None):
    with db_session(db_path) as con:
        cur = con.execute("DELETE FROM scenario_simulations WHERE id = ?", (int(scenario_id),))
        return cur.rowcount > 0


def classify_degradation_stage(health_index, failure_prob=None, rul_hours=None):
    """Classify machine into 5 documented degradation stages."""
    hi = _num(health_index, 100.0)
    p = _num(failure_prob, 0.0)
    r = _num(rul_hours, 120.0) if rul_hours is not None else 120.0
    if r <= 12 or p >= 0.80 or hi <= 20:
        return "Near failure"
    if r <= 24 or p >= 0.65 or hi <= 40:
        return "Severe degradation"
    if r <= 48 or p >= 0.35 or hi <= 65:
        return "Moderate degradation"
    if p >= 0.15 or hi <= 85:
        return "Early degradation"
    return "Healthy"


def build_operational_insights(machines, rankings, inspections, maint_records, alerts, eval_results=None, drift=None, cost=None):
    """Aggregate real operational, maintenance, and failure insights for Insights & Reports."""
    total_insp = len(inspections)
    completed_insp = sum(1 for i in inspections if i["status"] == "Completed")
    overdue_insp = sum(1 for i in inspections if i["status"] == "Overdue")
    pending_insp = sum(1 for i in inspections if i["status"] in ("Pending", "Scheduled", "In Progress"))
    completion_rate = round(completed_insp / total_insp * 100.0, 1) if total_insp else 0.0

    # Stage breakdown
    stage_order = ["Healthy", "Early degradation", "Moderate degradation", "Severe degradation", "Near failure"]
    stages = {s: 0 for s in stage_order}
    for m in machines:
        st = classify_degradation_stage(m.get("health_index"), m.get("failure_prob"), m.get("rul_hours"))
        stages[st] = stages.get(st, 0) + 1

    # Maintenance types breakdown
    maint_types = {}
    maint_cost_actual = 0.0
    for mr in maint_records:
        t = str(mr.get("action_type") or "Other")
        maint_types[t] = maint_types.get(t, 0) + 1
        maint_cost_actual += float(mr.get("cost") or 0.0)

    # Alert severity breakdown
    alert_sev = {"Critical": 0, "Warning": 0, "Informational": 0, "Healthy": 0}
    for a in alerts:
        sv = str(a.get("severity") or "Warning")
        alert_sev[sv] = alert_sev.get(sv, 0) + 1

    return {
        "workshop_health": {
            "total_machines": len(machines),
            "healthy": sum(1 for m in machines if m["status"] == "Healthy"),
            "warning": sum(1 for m in machines if m["status"] == "Warning"),
            "critical": sum(1 for m in machines if m["status"] == "Critical"),
            "avg_health_index": round(float(np.mean([m["health_index"] for m in machines if m.get("health_index") is not None])), 1) if machines else None,
            "avg_failure_prob_pct": round(float(np.mean([m["failure_prob_pct"] for m in machines if m.get("failure_prob_pct") is not None])), 1) if machines else None,
            "avg_rul_hours": round(float(np.mean([m["rul_hours"] for m in machines if m.get("rul_hours") is not None])), 1) if machines else None,
        },
        "degradation_stages": [{"stage": s, "count": stages[s]} for s in stage_order],
        "maintenance": {
            "total_inspections": total_insp,
            "completed_inspections": completed_insp,
            "pending_or_active": pending_insp,
            "overdue_inspections": overdue_insp,
            "completion_rate_pct": completion_rate,
            "maintenance_records_count": len(maint_records),
            "logged_maintenance_cost": round(maint_cost_actual, 2),
            "by_type": [{"type": k, "count": v} for k, v in maint_types.items()],
        },
        "alerts_summary": {
            "total": len(alerts),
            "unread": sum(1 for a in alerts if not a.get("is_read")),
            "open": sum(1 for a in alerts if not a.get("acknowledged")),
            "by_severity": [{"severity": k, "count": v} for k, v in alert_sev.items() if v > 0 or k in ("Critical", "Warning")],
        },
        "top_risk_machines": rankings[:5],
        "model_summary": {
            "classifier": eval_results["classification"]["best_model"] if eval_results else "N/A",
            "regressor": eval_results["rul_regression"]["best_model"] if eval_results else "N/A",
            "drift_severity": drift.get("severity") if drift and drift.get("available") else "N/A",
            "drift_psi": drift.get("overall_psi") if drift and drift.get("available") else None,
        },
        "cost_summary": cost,
    }


# ------------------------------------------------------------------
# 4. Maintenance Cost Analysis
# ------------------------------------------------------------------
def get_cost_settings(db_path=None):
    with db_session(db_path) as con:
        row = con.execute("SELECT * FROM cost_settings WHERE id = 1").fetchone()
        return dict(row) if row else {
            "inspection_cost": 250.0, "preventive_cost": 1200.0,
            "downtime_cost_per_hour": 650.0, "emergency_repair_cost": 5800.0,
            "planned_downtime_hours": 2.5, "emergency_downtime_hours": 14.0, "currency": "USD",
        }


def save_cost_settings(data, db_path=None):
    cur = get_cost_settings(db_path=db_path)
    vals = {}
    for k in ("inspection_cost", "preventive_cost", "downtime_cost_per_hour",
              "emergency_repair_cost", "planned_downtime_hours", "emergency_downtime_hours"):
        raw = data.get(k, cur[k])
        v = float(raw)
        if v < 0:
            raise ValueError(f"{k} cannot be negative.")
        vals[k] = round(v, 2)
    currency = str(data.get("currency", cur.get("currency", "USD"))).strip().upper()[:8] or "USD"

    with db_session(db_path) as con:
        con.execute("""
            UPDATE cost_settings
            SET inspection_cost=?, preventive_cost=?, downtime_cost_per_hour=?,
                emergency_repair_cost=?, planned_downtime_hours=?, emergency_downtime_hours=?,
                currency=?, updated_at=?
            WHERE id = 1
        """, (
            vals["inspection_cost"], vals["preventive_cost"], vals["downtime_cost_per_hour"],
            vals["emergency_repair_cost"], vals["planned_downtime_hours"], vals["emergency_downtime_hours"],
            currency, utc_now_iso(),
        ))
    return get_cost_settings(db_path=db_path)


def compute_cost_analysis(machines, db_path=None):
    """Transparent scenario-based preventive vs corrective maintenance cost estimation."""
    s = get_cost_settings(db_path=db_path)
    critical = [m for m in machines if m["status"] == "Critical"]
    warning = [m for m in machines if m["status"] == "Warning"]
    action_machines = critical + warning

    insp_cost = s["inspection_cost"]
    prev_cost = s["preventive_cost"]
    dt_rate = s["downtime_cost_per_hour"]
    emerg_cost = s["emergency_repair_cost"]
    plan_dt = s["planned_downtime_hours"]
    emerg_dt = s["emergency_downtime_hours"]

    planned_dt_cost_per = plan_dt * dt_rate
    emerg_dt_cost_per = emerg_dt * dt_rate

    # Preventive scenario: inspect Critical+Warning, perform planned maintenance on Critical + prob-weighted Warning
    est_inspections = len(action_machines)
    est_prev_repairs = len(critical) + 0.35 * len(warning)
    preventive_direct = est_inspections * insp_cost + est_prev_repairs * prev_cost
    preventive_downtime = est_prev_repairs * planned_dt_cost_per
    preventive_total = preventive_direct + preventive_downtime

    # Corrective (run-to-failure) scenario: expected emergency failures weighted by actual predicted failure probability
    expected_failures = sum(_num(m.get("failure_prob"), 0.0) for m in action_machines)
    corrective_direct = expected_failures * emerg_cost
    corrective_downtime = expected_failures * emerg_dt_cost_per
    corrective_total = corrective_direct + corrective_downtime

    potential_savings = corrective_total - preventive_total

    per_machine = []
    for m in action_machines:
        p = _num(m.get("failure_prob"), 0.0)
        pm = insp_cost + (prev_cost + planned_dt_cost_per if m["status"] == "Critical" else 0.35 * (prev_cost + planned_dt_cost_per))
        cm = p * (emerg_cost + emerg_dt_cost_per)
        per_machine.append({
            "machine_id": m["machine_id"],
            "status": m["status"],
            "failure_prob_pct": m.get("failure_prob_pct"),
            "preventive_est": round(pm, 2),
            "corrective_expected_est": round(cm, 2),
            "delta_savings_est": round(cm - pm, 2),
        })

    return {
        "settings": s,
        "counts": {"critical": len(critical), "warning": len(warning), "total_monitored": len(machines)},
        "expected_failures": round(expected_failures, 2),
        "preventive": {
            "direct_cost": round(preventive_direct, 2),
            "downtime_cost": round(preventive_downtime, 2),
            "total_cost": round(preventive_total, 2),
        },
        "corrective": {
            "direct_cost": round(corrective_direct, 2),
            "downtime_cost": round(corrective_downtime, 2),
            "total_cost": round(corrective_total, 2),
        },
        "potential_savings_est": round(potential_savings, 2),
        "per_machine": per_machine,
        "disclaimer": (
            "Illustrative Cost Estimate: All figures depend strictly on user-defined cost assumptions and model-predicted "
            "failure probabilities (not guaranteed financial savings). Expected corrective cost = sum(P_fail) × (Emergency Repair + Emergency Downtime)."
        ),
    }


# ------------------------------------------------------------------
# 5. Model Drift Detection (PSI + Distribution Shift)
# ------------------------------------------------------------------
def _compute_psi(ref_vals, cur_vals, bins=10):
    ref = np.asarray(ref_vals, dtype=float)
    cur = np.asarray(cur_vals, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if ref.size < 10 or cur.size < 5:
        return None
    qs = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if qs.size < 3:
        return 0.0
    qs[0] = -np.inf
    qs[-1] = np.inf
    r_cnt = np.histogram(ref, bins=qs)[0].astype(float)
    c_cnt = np.histogram(cur, bins=qs)[0].astype(float)
    r_pct = np.clip(r_cnt / max(r_cnt.sum(), 1.0), 1e-4, 1.0)
    c_pct = np.clip(c_cnt / max(c_cnt.sum(), 1.0), 1e-4, 1.0)
    return float(np.sum((c_pct - r_pct) * np.log(c_pct / r_pct)))


def compute_drift_report(active_df, dataset_meta=None, db_path=None, record_history=False):
    """Compare reference training distribution (IMS Test 1) against active dataset features."""
    if not IMS_FEATURES_PATH.exists() or active_df is None or active_df.empty:
        return {"available": False, "reason": "Reference training data or active dataset unavailable."}

    ref_df = pd.read_csv(IMS_FEATURES_PATH)
    if "experiment" in ref_df.columns:
        ref_train = ref_df[ref_df["experiment"] == "Test1"]
        if len(ref_train) >= 100:
            ref_df = ref_train

    features_report = []
    psi_vals = []
    ref_miss_rates, cur_miss_rates = [], []

    for col in DRIFT_MONITOR_FEATURES:
        if col not in ref_df.columns:
            continue
        r_ser = pd.to_numeric(ref_df[col], errors="coerce")
        r_miss = float(r_ser.isna().mean()) * 100.0
        ref_miss_rates.append(r_miss)

        if col not in active_df.columns:
            features_report.append({
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "available": False,
                "psi": None,
                "severity": "Unavailable",
                "ref_mean": _round_or_none(r_ser.mean(), 5),
                "cur_mean": None,
                "mean_shift_sigma": None,
                "ref_std": _round_or_none(r_ser.std(), 5),
                "cur_std": None,
                "missing_delta_pct": round(100.0 - r_miss, 1),
            })
            cur_miss_rates.append(100.0)
            continue

        c_ser = pd.to_numeric(active_df[col], errors="coerce")
        c_miss = float(c_ser.isna().mean()) * 100.0
        cur_miss_rates.append(c_miss)

        psi = _compute_psi(r_ser.to_numpy(), c_ser.to_numpy(), bins=10)
        r_mean, r_std = float(r_ser.mean()), float(max(r_ser.std(), 1e-9))
        c_mean = float(c_ser.mean()) if c_ser.notna().any() else None
        c_std = float(c_ser.std()) if c_ser.notna().sum() >= 2 else None
        shift_sig = abs(c_mean - r_mean) / r_std if c_mean is not None else None

        if psi is None:
            sev = "Insufficient Data"
        elif psi >= 0.25:
            sev = "High"
        elif psi >= 0.10:
            sev = "Moderate"
        else:
            sev = "Low"

        if psi is not None:
            psi_vals.append(psi)

        features_report.append({
            "feature": col,
            "label": FEATURE_LABELS.get(col, col),
            "available": True,
            "psi": round(psi, 4) if psi is not None else None,
            "severity": sev,
            "ref_mean": _round_or_none(r_mean, 5),
            "cur_mean": _round_or_none(c_mean, 5),
            "mean_shift_sigma": _round_or_none(shift_sig, 2),
            "ref_std": _round_or_none(r_std, 5),
            "cur_std": _round_or_none(c_std, 5),
            "missing_delta_pct": round(c_miss - r_miss, 2),
        })

    overall_psi = round(float(np.mean(psi_vals)), 4) if psi_vals else 0.0
    drifted_cnt = sum(1 for f in features_report if f["severity"] in ("Moderate", "High"))
    high_cnt = sum(1 for f in features_report if f["severity"] == "High")
    miss_delta = round(float(np.mean(cur_miss_rates) - np.mean(ref_miss_rates)), 2) if ref_miss_rates else 0.0

    overall_sev = "High" if (overall_psi >= 0.25 or high_cnt >= 3) else ("Moderate" if (overall_psi >= 0.10 or drifted_cnt >= 2) else "Low")
    if overall_sev == "High":
        rec = "Significant sensor distribution shift detected. Inspect sensor calibration, operating load changes, and collect labelled failure runs before retraining."
    elif overall_sev == "Moderate":
        rec = "Moderate feature drift observed (expected across different bearings/experiments or load regimes). Continue monitoring PSI and review top shifted features."
    else:
        rec = "Feature distributions closely align with the reference training dataset. No immediate retraining triggered."

    if record_history and db_path:
        with db_session(db_path) as con:
            con.execute("""
                INSERT INTO drift_history (dataset_id, dataset_name, overall_psi, severity, drifted_features, missing_rate_delta, summary_json, checked_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                dataset_meta.get("id") if dataset_meta else None,
                dataset_meta.get("name") if dataset_meta else "Active Dataset",
                overall_psi, overall_sev, drifted_cnt, miss_delta,
                json.dumps({"high_features": high_cnt, "features_checked": len(features_report)}),
                utc_now_iso(),
            ))

    history = []
    if db_path:
        with db_session(db_path) as con:
            rows = con.execute("SELECT * FROM drift_history ORDER BY id DESC LIMIT 15").fetchall()
            history = [dict(r) for r in rows]

    return {
        "available": True,
        "reference_label": "IMS Test 1 (Training Baseline)",
        "active_label": dataset_meta.get("name") if dataset_meta else "Active Dataset",
        "overall_psi": overall_psi,
        "severity": overall_sev,
        "drifted_features_count": drifted_cnt,
        "high_drift_count": high_cnt,
        "missing_rate_delta_pct": miss_delta,
        "recommendation": rec,
        "features": features_report,
        "history": history,
        "distinction_note": (
            "Important: Data drift measures changes in input sensor distributions (PSI). It does NOT prove model accuracy has "
            "decreased — actual accuracy/MAE degradation can only be measured when ground-truth failure labels exist for the new data."
        ),
    }


# ------------------------------------------------------------------
# 6. Unified Failure Event Timeline
# ------------------------------------------------------------------
def build_event_timeline(machine_df, alerts, inspections, maint_records, category_filter=None, start_q=None, end_q=None):
    """Build a factual chronological event timeline from real dataset records & DB logs."""
    events = []
    mid = str(machine_df["machine_id"].iloc[0]) if not machine_df.empty else ""

    # 1. Sensor abnormalities (sample notable peaks to avoid flooding UI)
    if not machine_df.empty and "abnormal_vibration" in machine_df.columns:
        abn = machine_df[machine_df["abnormal_vibration"] == 1]
        if not abn.empty:
            step = max(1, len(abn) // 10)
            for _, r in abn.iloc[::step].iterrows():
                events.append({
                    "timestamp": pd.to_datetime(r["timestamp"]).strftime("%Y-%m-%d %H:%M:%S"),
                    "category": "Abnormality",
                    "severity": "Warning" if _num(r.get("rms_zscore")) < 6.3 else "Critical",
                    "machine_id": mid,
                    "title": f"Abnormal vibration excursion (z={_num(r.get('rms_zscore')):+.1f}σ)",
                    "description": f"RMS={_num(r.get('rms')):.4f}, Kurtosis={_num(r.get('kurtosis')):.2f}, Health Index={_num(r.get('health_index')):.1f}/100.",
                })

    # 2. Risk & RUL threshold crossing milestones (first crossing in run)
    if not machine_df.empty:
        for col, thr, op, cat, lbl in [
            ("failure_prob", THRESHOLDS["prob_warning"], ">=", "Risk Shift", "Failure probability crossed Warning (35%)"),
            ("failure_prob", THRESHOLDS["prob_critical"], ">=", "Risk Shift", "Failure probability crossed Critical (65%)"),
            ("rul_hours", THRESHOLDS["rul_warning_hours"], "<=", "RUL Milestone", "Estimated RUL dropped below 48 operating hours"),
            ("rul_hours", THRESHOLDS["rul_critical_hours"], "<=", "RUL Milestone", "Estimated RUL dropped below 20 operating hours"),
        ]:
            if col not in machine_df.columns:
                continue
            mask = (machine_df[col] >= thr) if op == ">=" else (machine_df[col] <= thr)
            sub = machine_df[mask]
            if not sub.empty:
                r = sub.iloc[0]
                events.append({
                    "timestamp": pd.to_datetime(r["timestamp"]).strftime("%Y-%m-%d %H:%M:%S"),
                    "category": cat,
                    "severity": "Critical" if ("Critical" in lbl or "20" in lbl) else "Warning",
                    "machine_id": mid,
                    "title": lbl,
                    "description": f"Observed at {_num(r.get('operating_hours')):.1f} operating hours (RMS={_num(r.get('rms')):.4f}).",
                })

        # 3. Documented end-of-test failure event (ONLY if failed_bearing == 1!)
        if int(machine_df["failed_bearing"].iloc[0] or 0) == 1:
            last = machine_df.iloc[-1]
            events.append({
                "timestamp": pd.to_datetime(last["timestamp"]).strftime("%Y-%m-%d %H:%M:%S"),
                "category": "Failure Event",
                "source_kind": "Actual Recorded",
                "severity": "Critical",
                "machine_id": mid,
                "title": f"Documented IMS run-to-failure endpoint ({last.get('defect_type', 'Bearing failure')})",
                "description": f"End of NASA IMS experiment after {_num(last.get('operating_hours')):.1f} operating hours.",
            })

    # 4. Persisted Alerts
    for a in alerts:
        events.append({
            "timestamp": a.get("data_timestamp") or a.get("created_at") or "",
            "category": "Alert",
            "severity": a.get("severity", "Warning"),
            "machine_id": mid,
            "title": f"{a.get('severity')} Alert: {str(a.get('alert_type', '')).replace('_', ' ')}",
            "description": f"{a.get('message', '')} Action: {a.get('recommended_action', '')}",
        })

    # 5. Inspections
    for ins in inspections:
        events.append({
            "timestamp": ins.get("completed_at") or ins.get("scheduled_date") or ins.get("updated_at") or ins.get("created_at") or "",
            "category": "Inspection",
            "severity": "Healthy" if ins.get("status") == "Completed" else ("Critical" if ins.get("priority") == "Critical" else "Warning"),
            "machine_id": mid,
            "title": f"Inspection ({ins.get('status')}) — Priority {ins.get('priority')}",
            "description": f"Technician: {ins.get('technician', 'Unassigned')}. {ins.get('notes') or ins.get('recommended_action') or ''}",
        })

    # 6. Maintenance Records
    for mr in maint_records:
        events.append({
            "timestamp": mr.get("performed_at") or "",
            "category": "Maintenance",
            "severity": "Healthy",
            "machine_id": mid,
            "title": f"Maintenance: {mr.get('action_type')}" + (" (Baseline Reset)" if mr.get("reset_baseline") else ""),
            "description": f"By {mr.get('performed_by', 'Technician')}. {mr.get('notes', '')}",
        })

    # Apply filters
    if category_filter and category_filter != "All":
        events = [e for e in events if e["category"] == category_filter]
    if start_q:
        events = [e for e in events if (e["timestamp"] or "")[:10] >= start_q]
    if end_q:
        events = [e for e in events if (e["timestamp"] or "")[:10] <= end_q]

    events.sort(key=lambda e: e.get("timestamp") or "", reverse=True)
    return events


# ------------------------------------------------------------------
# 7. Multi-Machine Side-by-Side Comparison
# ------------------------------------------------------------------
def compare_machines(scored_df, machine_ids, alerts, maint_records, risk_lookup=None, points=40):
    """Compare 2 to 4 machines on consistent normalized life % scales."""
    ids = [str(x).strip() for x in machine_ids if str(x).strip()]
    ids = list(dict.fromkeys(ids))[:4]
    if len(ids) < 2:
        raise ValueError("Please select at least 2 distinct machines to compare.")

    summaries = []
    life_labels = [f"{int(round(i / (points - 1) * 100))}%" for i in range(points)]
    series_hi, series_prob, series_rms = [], [], []

    for mid in ids:
        g = scored_df[scored_df["machine_id"].astype(str) == mid].sort_values("timestamp")
        if g.empty:
            continue
        last = g.iloc[-1]
        m_alerts = [a for a in alerts if str(a["machine_id"]) == mid]
        m_maint = [m for m in maint_records if str(m["machine_id"]) == mid]
        r_info = (risk_lookup or {}).get(mid, {})

        idx = np.linspace(0, len(g) - 1, points, dtype=int)
        sub = g.iloc[idx]
        series_hi.append({"machine_id": mid, "label": str(last.get("machine_label") or mid), "data": [_round_or_none(v, 1) for v in sub["health_index"]]})
        series_prob.append({"machine_id": mid, "label": str(last.get("machine_label") or mid), "data": [_round_or_none(_num(v) * 100.0, 1) for v in sub["failure_prob"]]})
        series_rms.append({"machine_id": mid, "label": str(last.get("machine_label") or mid), "data": [_round_or_none(v, 5) for v in sub["rms"]]})

        summaries.append({
            "machine_id": mid,
            "machine_label": str(last.get("machine_label") or mid),
            "experiment": str(last.get("experiment") or ""),
            "status": str(last.get("status") or "Healthy"),
            "risk_score": r_info.get("risk_score"),
            "risk_rank": r_info.get("rank"),
            "failure_prob_pct": _round_or_none(_num(last.get("failure_prob")) * 100.0, 1),
            "rul_hours": _round_or_none(last.get("rul_hours"), 1),
            "health_index": _round_or_none(last.get("health_index"), 1),
            "rms": _round_or_none(last.get("rms"), 5),
            "rms_ratio": _round_or_none(last.get("rms_ratio_smooth"), 2),
            "kurtosis": _round_or_none(last.get("kurtosis"), 3),
            "operating_hours": _round_or_none(last.get("operating_hours"), 1),
            "alert_count": len(m_alerts),
            "open_alert_count": sum(1 for a in m_alerts if not a.get("acknowledged")),
            "maintenance_count": len(m_maint),
            "defect_type": str(last.get("defect_type") or "Unknown"),
            "recommended_action": r_info.get("recommended_action", "Monitor"),
        })

    if len(summaries) < 2:
        raise ValueError("Could not find at least 2 valid machines in the active dataset.")

    summaries.sort(key=lambda x: (-(x["failure_prob_pct"] or 0.0), (x["rul_hours"] if x["rul_hours"] is not None else 999)))
    top = summaries[0]
    low = summaries[-1]
    diff_prob = round((top["failure_prob_pct"] or 0) - (low["failure_prob_pct"] or 0), 1)
    diff_rul = round((low["rul_hours"] or 0) - (top["rul_hours"] or 0), 1)

    return {
        "machines": summaries,
        "life_labels": life_labels,
        "trends": {
            "health_index": series_hi,
            "failure_prob_pct": series_prob,
            "rms": series_rms,
        },
        "priority_recommendation": (
            f"Prioritize {top['machine_label']} ({top['machine_id']}) over {low['machine_label']} ({low['machine_id']}): "
            f"{diff_prob:+.1f}% failure probability gap and {diff_rul:+.1f}h RUL difference."
        ),
    }
