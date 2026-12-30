"""Flask routes for all five sections and complete REST API."""
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Blueprint, Response, current_app, jsonify, render_template, request

from backend.alerts import (
    acknowledge_alert,
    get_alerts,
    get_unread_alert_count,
    mark_alert_read,
    mark_all_alerts_read,
    sync_alerts_for_fleet,
    sync_system_alert,
)
from backend.analytics import (
    build_digital_twin_state,
    build_event_timeline,
    build_operational_insights,
    classify_degradation_stage,
    compare_machines,
    compute_cost_analysis,
    compute_drift_report,
    compute_risk_ranking,
    delete_scenario,
    get_cost_settings,
    list_saved_scenarios,
    rename_scenario,
    run_what_if_simulation,
    save_cost_settings,
)
from backend.assistant import answer_question, build_suggested_questions
from backend.database import (
    db_session,
    get_active_dataset,
    get_thresholds,
    list_datasets,
    register_dataset,
    save_thresholds,
    set_active_dataset,
)
from backend.inspection_service import (
    add_audit_log,
    add_maintenance_record,
    create_inspection,
    delete_inspection,
    list_audit_log,
    list_inspections,
    list_maintenance_records,
    seed_initial_inspections,
    update_inspection,
)
from backend.predictor import FEATURE_LABELS
from backend.reports import (
    build_comparison_pdf,
    build_excel_workbook,
    build_health_pdf,
    build_maintenance_pdf,
    build_model_performance_pdf,
    generate_csv_bytes,
)
from backend.upload_service import commit_staged_upload, validate_upload_bytes
from config import (
    IMS_FEATURES_PATH,
    IMS_INFO_PATH,
    MAX_CONTENT_LENGTH,
    PREDICTION_HORIZON_HOURS,
    RUL_CAP_HOURS,
    THRESHOLDS,
    UPLOADS_DIR,
)

bp = Blueprint("main", __name__)


def _clean_val(v, ndigits=4):
    if v is None or (isinstance(v, (float, np.floating)) and (np.isnan(v) or np.isinf(v))):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return round(float(v), ndigits)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    return v


def _state():
    return current_app.extensions["forecaster_state"]


def _ensure_loaded():
    """Return active scored DataFrame, reloading if dataset switched."""
    st = _state()
    if st["scored_df"] is None:
        _load_active_dataset_into_state(current_app)
    return st["scored_df"]


def _load_active_dataset_into_state(app, force_path=None, dataset_id=None):
    st = app.extensions["forecaster_state"]
    db_path = app.config["DB_PATH"]
    engine = st["engine"]

    active = get_active_dataset(db_path=db_path)
    csv_path = None
    source_type = "ims_real"
    schema_type = "ims_features"
    ds_name = "NASA IMS Bearing Dataset"

    if force_path:
        csv_path = Path(force_path)
    elif active and active.get("filename"):
        if active["source_type"] == "ims_real" and IMS_FEATURES_PATH.exists():
            csv_path = IMS_FEATURES_PATH
            source_type = "ims_real"
            schema_type = active["schema_type"]
            ds_name = active["name"]
            dataset_id = active["id"]
        else:
            cand = UPLOADS_DIR / active["filename"]
            if cand.exists():
                csv_path = cand
                source_type = active["source_type"]
                schema_type = active["schema_type"]
                ds_name = active["name"]
                dataset_id = active["id"]
    elif IMS_FEATURES_PATH.exists():
        csv_path = IMS_FEATURES_PATH

    if csv_path is None or not csv_path.exists():
        st["scored_df"] = pd.DataFrame()
        st["dataset_id"] = None
        st["dataset_meta"] = None
        return

    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    df = df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)
    use_oof = (source_type == "ims_real")
    scored = engine.score_dataframe(df, use_oof_if_present=use_oof)

    # Register default real IMS dataset once if datasets table is empty
    if dataset_id is None and active is None and source_type == "ims_real":
        dataset_id = register_dataset(
            name="NASA IMS Bearing Run-to-Failure Dataset",
            filename=IMS_FEATURES_PATH.name,
            source_type="ims_real",
            schema_type="ims_features",
            row_count=len(scored),
            machine_count=int(scored["machine_id"].nunique()),
            start_time=scored["timestamp"].min().strftime("%Y-%m-%d %H:%M:%S"),
            end_time=scored["timestamp"].max().strftime("%Y-%m-%d %H:%M:%S"),
            columns=list(df.columns),
            validation={"valid": True, "source": "Official IMS archive (Sets 1, 2, 3)"},
            notes="Real run-to-failure bearing vibration snapshots at 20 kHz.",
            is_active=True,
            db_path=db_path,
        )

    st["scored_df"] = scored
    st["dataset_id"] = dataset_id
    st["dataset_meta"] = {
        "id": dataset_id,
        "name": ds_name,
        "source_type": source_type,
        "schema_type": schema_type,
        "row_count": int(len(scored)),
        "machine_count": int(scored["machine_id"].nunique()),
        "start_time": scored["timestamp"].min().strftime("%Y-%m-%d %H:%M:%S"),
        "end_time": scored["timestamp"].max().strftime("%Y-%m-%d %H:%M:%S"),
    }

    # Sync deduplicated alerts & seed initial inspections based on real scored latest state
    latest = scored.groupby("machine_id", sort=False).tail(1)
    sync_alerts_for_fleet(latest, dataset_id=dataset_id, db_path=db_path)

    # Seed model_training_history once from real evaluation_results.json
    if engine.eval_results:
        with db_session(db_path) as con:
            tcnt = con.execute("SELECT COUNT(*) FROM model_training_history").fetchone()[0]
            if tcnt == 0:
                best_c = engine.eval_results["classification"]["best_model"]
                c_entry = next((m for m in engine.eval_results["classification"]["models"] if m["model"] == best_c), None)
                best_r = engine.eval_results["rul_regression"]["best_model"]
                r_entry = next((m for m in engine.eval_results["rul_regression"]["models"] if m["model"] == best_r), None)
                rows_n = engine.eval_results["dataset"]["total_rows"]
                ts_gen = engine.eval_results.get("generated_at", "")
                if c_entry:
                    con.execute("""
                        INSERT INTO model_training_history
                        (model_type, selected_model, primary_metric_name, primary_metric_value, dataset_rows, notes, trained_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, ("Failure Classifier", best_c, "LOEO PR-AUC", c_entry["loeo_cv"]["pr_auc"], rows_n,
                          "Experiment-level 3-fold LOEO CV across NASA IMS bearings", ts_gen))
                if r_entry:
                    con.execute("""
                        INSERT INTO model_training_history
                        (model_type, selected_model, primary_metric_name, primary_metric_value, dataset_rows, notes, trained_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, ("RUL Regressor", best_r, "LOBO MAE (h)", r_entry["lobo_cv"]["mae"], rows_n,
                          "Bearing-level 4-fold LOBO CV on confirmed failed bearings", ts_gen))

    fleet_summary = [_serialize_machine_row(r, engine) for _, r in latest.iterrows()]
    seed_initial_inspections(fleet_summary, db_path=db_path)


def _serialize_machine_row(r, engine):
    has_xy = pd.notna(r.get("rms_x")) and pd.notna(r.get("rms_y"))
    has_fft = pd.notna(r.get("spectral_energy"))
    has_temp = pd.notna(r.get("temperature"))
    prob = _clean_val(r.get("failure_prob"), 4)
    rul = _clean_val(r.get("rul_hours"), 1)
    ts_dt = pd.to_datetime(r["timestamp"])
    eol_est = (ts_dt + pd.Timedelta(hours=float(rul))).strftime("%Y-%m-%d %H:%M") if rul is not None else None
    return {
        "machine_id": str(r.get("machine_id")),
        "machine_label": str(r.get("machine_label") or r.get("machine_id")),
        "experiment": str(r.get("experiment") or "Dataset"),
        "axes_available": str(r.get("axes_available") or "Single axis"),
        "defect_type": str(r.get("defect_type") or "Unknown"),
        "failed_bearing": bool(int(r.get("failed_bearing", 0) or 0)),
        "timestamp": ts_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "operating_hours": _clean_val(r.get("operating_hours"), 1),
        "elapsed_hours": _clean_val(r.get("elapsed_hours"), 1),
        "failure_prob": prob,
        "failure_prob_pct": round(prob * 100.0, 1) if prob is not None else None,
        "rul_hours": rul,
        "rul_low": _clean_val(r.get("rul_low"), 1),
        "rul_high": _clean_val(r.get("rul_high"), 1),
        "rul_std": _clean_val(r.get("rul_std"), 1),
        "eol_estimate": eol_est,
        "true_rul_hours": _clean_val(r.get("true_rul_hours"), 1),
        "health_index": _clean_val(r.get("health_index"), 1),
        "status": str(r.get("status") or "Healthy"),
        "status_color": str(r.get("status_color") or "#0f9d58"),
        "sustained_alert": bool(int(r.get("sustained_alert", 0) or 0)),
        "abnormal_vibration": bool(int(r.get("abnormal_vibration", 0) or 0)),
        "rms": _clean_val(r.get("rms"), 5),
        "rms_ratio": _clean_val(r.get("rms_ratio_smooth"), 2),
        "kurtosis": _clean_val(r.get("kurtosis"), 3),
        "peak_to_peak": _clean_val(r.get("peak_to_peak"), 4),
        "crest_factor": _clean_val(r.get("crest_factor"), 3),
        "rpm": _clean_val(r.get("rpm"), 0),
        "radial_load_lbs": _clean_val(r.get("radial_load_lbs"), 0),
        "temperature": _clean_val(r.get("temperature"), 1),
        "has_xy": bool(has_xy),
        "has_fft": bool(has_fft),
        "has_temperature": bool(has_temp),
        "prediction_source": str(r.get("prediction_source") or ""),
        "rul_source": str(r.get("rul_source") or ""),
        "horizon_hours": engine.horizon_hours,
        "evidence": engine.explain_row(r, top_k=4),
    }


# ------------------------------------------------------------------
# Main UI Route (single clean shell with EXACTLY 5 sections)
# ------------------------------------------------------------------
@bp.get("/")
def home():
    return render_template("index.html")


@bp.get("/api/system/status")
def system_status():
    st = _state()
    engine = st["engine"]
    df = _ensure_loaded()
    ims_info = None
    if IMS_INFO_PATH.exists():
        try:
            ims_info = json.loads(IMS_INFO_PATH.read_text(encoding="utf-8"))
        except Exception:
            ims_info = None
    return jsonify({
        "status": "online",
        "models_ready": engine.is_ready,
        "classifier_model": engine.clf_name,
        "rul_model": engine.rul_name,
        "prediction_horizon_hours": engine.horizon_hours,
        "rul_cap_hours": engine.rul_cap_hours,
        "thresholds": get_thresholds(db_path=current_app.config["DB_PATH"]),
        "active_dataset": st["dataset_meta"],
        "has_data": df is not None and not df.empty,
        "ims_dataset_available": IMS_FEATURES_PATH.exists(),
        "ims_info": ims_info,
        "server_time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    })


# ------------------------------------------------------------------
# Section 1: Dashboard API
# ------------------------------------------------------------------
@bp.get("/api/dashboard")
def dashboard():
    df = _ensure_loaded()
    st = _state()
    engine = st["engine"]
    db_path = current_app.config["DB_PATH"]

    if df is None or df.empty:
        return jsonify({
            "empty": True,
            "message": "No dataset loaded. Please run dataset preparation or upload a CSV dataset.",
            "summary": {"total_machines": 0, "healthy": 0, "warning": 0, "critical": 0,
                        "avg_failure_prob_pct": None, "avg_rul_hours": None},
            "machines": [],
            "degradation_trend": [],
            "recent_alerts": [],
            "recent_inspections": [],
            "recent_maintenance": [],
            "thresholds": THRESHOLDS,
        })

    # Optional timestamp snapshot filter (allows viewing fleet health at any point in history)
    as_of_str = request.args.get("as_of")
    view_df = df
    if as_of_str:
        as_of_dt = pd.to_datetime(as_of_str, errors="coerce")
        if pd.notna(as_of_dt):
            filtered = df[df["timestamp"] <= as_of_dt + pd.Timedelta(hours=23, minutes=59, seconds=59)]
            if not filtered.empty:
                view_df = filtered

    # Optional experiment filter
    exp_filter = request.args.get("experiment", "").strip()
    if exp_filter and exp_filter != "All":
        sub = view_df[view_df["experiment"] == exp_filter]
        if not sub.empty:
            view_df = sub

    # Optional "end-of-life replay offset" vs "latest snapshot"
    latest = view_df.groupby("machine_id", sort=False).tail(1)
    machines = [_serialize_machine_row(r, engine) for _, r in latest.iterrows()]
    machines.sort(key=lambda m: (
        {"Critical": 0, "Warning": 1, "Healthy": 2}.get(m["status"], 3),
        -(m["failure_prob"] if m["failure_prob"] is not None else -1),
        (m["health_index"] if m["health_index"] is not None else 999),
    ))

    counts = {
        "Healthy": sum(1 for m in machines if m["status"] == "Healthy"),
        "Warning": sum(1 for m in machines if m["status"] == "Warning"),
        "Critical": sum(1 for m in machines if m["status"] == "Critical"),
    }
    probs = [m["failure_prob_pct"] for m in machines if m["failure_prob_pct"] is not None]
    ruls = [m["rul_hours"] for m in machines if m["rul_hours"] is not None]
    his = [m["health_index"] for m in machines if m["health_index"] is not None]

    # Normalized degradation trend (aligned by progress % of each bearing's run for clean fleet comparison)
    # Plus actual operating-hour progression for each failed bearing & healthy fleet average
    trend_series = []
    for mid, g in view_df.groupby("machine_id", sort=False):
        if int(g["failed_bearing"].iloc[0]) == 1 or len(machines) <= 6:
            step = max(1, len(g) // 45)
            sub = g.iloc[::step]
            trend_series.append({
                "machine_id": str(mid),
                "label": str(g["machine_label"].iloc[0]),
                "failed": bool(int(g["failed_bearing"].iloc[0])),
                "points": [
                    {
                        "x": _clean_val(row["operating_hours"], 1),
                        "health_index": _clean_val(row["health_index"], 1),
                        "failure_prob_pct": round(float(row["failure_prob"]) * 100.0, 1) if pd.notna(row["failure_prob"]) else None,
                        "rms": _clean_val(row["rms"], 5),
                    }
                    for _, row in sub.iterrows()
                ],
            })

    # Risk distribution histogram buckets (0-20, 20-40, 40-60, 60-80, 80-100%)
    risk_bins = [
        {"label": "0-20%", "count": sum(1 for p in probs if p < 20)},
        {"label": "20-40%", "count": sum(1 for p in probs if 20 <= p < 40)},
        {"label": "40-60%", "count": sum(1 for p in probs if 40 <= p < 60)},
        {"label": "60-80%", "count": sum(1 for p in probs if 60 <= p < 80)},
        {"label": "80-100%", "count": sum(1 for p in probs if p >= 80)},
    ]

    experiments = sorted(df["experiment"].dropna().astype(str).unique().tolist())
    all_alerts = get_alerts(limit=200, db_path=db_path)
    recent_alerts = all_alerts[:12]
    all_inspections = list_inspections(db_path=db_path)
    recent_inspections = all_inspections[:6]
    recent_maintenance = list_maintenance_records(limit=6, db_path=db_path)

    # Risk ranking + Cost analysis + Activity timeline
    risk_data = compute_risk_ranking(machines, view_df, all_alerts, rul_cap=engine.rul_cap_hours)
    cost_data = compute_cost_analysis(machines, db_path=db_path)
    rank_map = {r["machine_id"]: r for r in risk_data["rankings"]}
    for m in machines:
        rk = rank_map.get(m["machine_id"], {})
        m["risk_score"] = rk.get("risk_score")
        m["risk_rank"] = rk.get("rank")
        m["main_risk_contributor"] = rk.get("main_contributor")

    # Activity timeline (combined recent alerts, inspections, maintenance)
    activity = []
    for a in recent_alerts[:5]:
        activity.append({"time": a.get("data_timestamp") or a.get("created_at"), "type": "Alert", "severity": a["severity"], "machine_id": a["machine_id"], "text": a["message"]})
    for i in recent_inspections[:4]:
        activity.append({"time": i.get("updated_at") or i.get("created_at"), "type": "Inspection", "severity": "Healthy" if i["status"] == "Completed" else ("Critical" if i["priority"] == "Critical" else "Warning"), "machine_id": i["machine_id"], "text": f"{i['status']} ({i['priority']}) — {i['technician']}"})
    for mr in recent_maintenance[:4]:
        activity.append({"time": mr.get("performed_at"), "type": "Maintenance", "severity": "Healthy", "machine_id": mr["machine_id"], "text": f"{mr['action_type']} by {mr['performed_by']}"})
    activity.sort(key=lambda x: x.get("time") or "", reverse=True)

    return jsonify({
        "empty": False,
        "dataset": st["dataset_meta"],
        "experiments": experiments,
        "last_updated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "summary": {
            "total_machines": len(machines),
            "healthy": counts["Healthy"],
            "warning": counts["Warning"],
            "critical": counts["Critical"],
            "avg_failure_prob_pct": round(float(np.mean(probs)), 1) if probs else None,
            "avg_rul_hours": round(float(np.mean(ruls)), 1) if ruls else None,
            "avg_health_index": round(float(np.mean(his)), 1) if his else None,
            "open_alerts": sum(1 for a in all_alerts if not a.get("acknowledged")),
            "pending_inspections": sum(1 for i in all_inspections if i["status"] == "Pending"),
        },
        "health_distribution": [
            {"label": "Healthy", "count": counts["Healthy"], "color": "#22C55E"},
            {"label": "Warning", "count": counts["Warning"], "color": "#F59E0B"},
            {"label": "Critical", "count": counts["Critical"], "color": "#EF4444"},
        ],
        "risk_distribution": risk_bins,
        "risk_ranking": risk_data,
        "cost_analysis": cost_data,
        "activity_timeline": activity[:10],
        "machines": machines,
        "degradation_trend": trend_series,
        "recent_alerts": recent_alerts,
        "recent_inspections": recent_inspections,
        "recent_maintenance": recent_maintenance,
        "thresholds": get_thresholds(db_path=db_path),
        "unread_alerts": get_unread_alert_count(db_path=db_path),
        "prediction_horizon_hours": engine.horizon_hours,
        "rul_cap_hours": engine.rul_cap_hours,
        "classifier_model": engine.clf_name,
        "rul_model": engine.rul_name,
        "time_bounds": {
            "min": df["timestamp"].min().strftime("%Y-%m-%d"),
            "max": df["timestamp"].max().strftime("%Y-%m-%d"),
        },
    })


# Legacy compatibility endpoint preserved
@bp.get("/api/fleet")
def fleet_legacy():
    df = _ensure_loaded()
    engine = _state()["engine"]
    if df is None or df.empty:
        return jsonify({"date": None, "machines": []})
    latest = df.groupby("machine_id", sort=False).tail(1)
    machines = [_serialize_machine_row(r, engine) for _, r in latest.iterrows()]
    return jsonify({
        "date": df["timestamp"].max().strftime("%Y-%m-%d"),
        "machines": machines,
    })


# ------------------------------------------------------------------
# Section 2: Machine Replay & Degradation Analysis API
# ------------------------------------------------------------------
@bp.get("/api/machines")
def list_machines():
    df = _ensure_loaded()
    engine = _state()["engine"]
    if df is None or df.empty:
        return jsonify({"machines": []})
    latest = df.groupby("machine_id", sort=False).tail(1)
    return jsonify({"machines": [_serialize_machine_row(r, engine) for _, r in latest.iterrows()]})


@bp.get("/api/machine/<machine_id>")
def machine_replay(machine_id):
    df = _ensure_loaded()
    engine = _state()["engine"]
    if df is None or df.empty:
        return jsonify(error="No dataset loaded"), 404

    g = df[df["machine_id"].astype(str) == str(machine_id)].copy()
    if g.empty:
        return jsonify(error=f"Unknown machine/bearing: {machine_id}"), 404

    g = g.sort_values("timestamp")
    full_min_ts = g["timestamp"].min()
    full_max_ts = g["timestamp"].max()

    # Optional timestamp range filter
    start_q = request.args.get("start")
    end_q = request.args.get("end")
    if start_q:
        sdt = pd.to_datetime(start_q, errors="coerce")
        if pd.notna(sdt):
            g = g[g["timestamp"] >= sdt]
    if end_q:
        edt = pd.to_datetime(end_q, errors="coerce")
        if pd.notna(edt):
            g = g[g["timestamp"] <= edt + pd.Timedelta(hours=23, minutes=59, seconds=59)]
    if g.empty:
        return jsonify(error="No readings match the selected timestamp range."), 400

    # Preserve exact baseline vs current comparison before downsampling
    baseline_slice = df[df["machine_id"].astype(str) == str(machine_id)].sort_values("timestamp").head(50)
    latest_row = g.iloc[-1]
    current_info = _serialize_machine_row(latest_row, engine)

    # Smart downsampling for fast interactive browser charts (preserves first & last reading + anomaly peaks!)
    max_pts = min(int(request.args.get("max_points", 320)), 800)
    if len(g) > max_pts:
        idx = set(np.linspace(0, len(g) - 1, max_pts, dtype=int).tolist())
        idx.add(0)
        idx.add(len(g) - 1)
        # Always keep top 10 abnormal RMS spikes so degradation spikes never disappear
        top_spikes = np.argsort(g["rms"].fillna(0).to_numpy())[-10:].tolist()
        idx.update(top_spikes)
        g_plot = g.iloc[sorted(idx)]
    else:
        g_plot = g

    has_xy = bool(g["rms_x"].notna().any() and g["rms_y"].notna().any()) if "rms_x" in g.columns and "rms_y" in g.columns else False
    has_fft = bool(g["spectral_energy"].notna().any()) if "spectral_energy" in g.columns else False
    has_temp = bool(g["temperature"].notna().any()) if "temperature" in g.columns else False
    has_load = bool(g["radial_load_lbs"].notna().any()) if "radial_load_lbs" in g.columns else False
    has_rpm = bool(g["rpm"].notna().any()) if "rpm" in g.columns else False

    def ser(col, nd=5):
        if col not in g_plot.columns:
            return [None] * len(g_plot)
        return [_clean_val(v, nd) for v in g_plot[col].to_numpy()]

    timestamps = g_plot["timestamp"].dt.strftime("%Y-%m-%d %H:%M").tolist()
    op_hours = ser("operating_hours", 1)

    # Build historical vs current comparison table
    def cmp_metric(col, label, unit="", nd=5):
        if col not in g.columns or g[col].dropna().empty:
            return None
        b_val = float(baseline_slice[col].dropna().median()) if col in baseline_slice.columns and not baseline_slice[col].dropna().empty else None
        c_val = float(latest_row[col]) if pd.notna(latest_row[col]) else None
        pct = None
        if b_val is not None and c_val is not None and abs(b_val) > 1e-9:
            pct = round((c_val - b_val) / abs(b_val) * 100.0, 1)
        return {
            "metric": label,
            "unit": unit,
            "baseline": round(b_val, nd) if b_val is not None else None,
            "current": round(c_val, nd) if c_val is not None else None,
            "change_pct": pct,
        }

    comparison = [x for x in [
        cmp_metric("rms", "Vibration RMS", "g", 5),
        cmp_metric("std", "Std Deviation", "g", 5),
        cmp_metric("variance", "Variance", "g²", 6),
        cmp_metric("peak_to_peak", "Peak-to-Peak", "g", 4),
        cmp_metric("crest_factor", "Crest Factor", "", 3),
        cmp_metric("skewness", "Skewness", "", 3),
        cmp_metric("kurtosis", "Kurtosis (excess)", "", 3),
        cmp_metric("spectral_energy", "Spectral Energy", "g²/Hz", 6),
        cmp_metric("bpfo_amp", "BPFO Envelope Amp", "g", 5),
        cmp_metric("bpfi_amp", "BPFI Envelope Amp", "g", 5),
        cmp_metric("bsf_amp", "BSF Envelope Amp", "g", 5),
        cmp_metric("health_index", "Health Index", "/100", 1),
    ] if x is not None]

    # Abnormal reading summary
    abn_df = g[g["abnormal_vibration"] == 1] if "abnormal_vibration" in g.columns else pd.DataFrame()
    abnormal_events = []
    if not abn_df.empty:
        tail_abn = abn_df.tail(15)
        for _, ar in tail_abn.iterrows():
            abnormal_events.append({
                "timestamp": pd.to_datetime(ar["timestamp"]).strftime("%Y-%m-%d %H:%M"),
                "operating_hours": _clean_val(ar.get("operating_hours"), 1),
                "rms": _clean_val(ar.get("rms"), 5),
                "rms_zscore": _clean_val(ar.get("rms_zscore"), 2),
                "kurtosis": _clean_val(ar.get("kurtosis"), 2),
                "health_index": _clean_val(ar.get("health_index"), 1),
            })

    # Alerts & maintenance history for this specific machine
    db_path = current_app.config["DB_PATH"]
    machine_alerts = get_alerts(limit=20, machine_id=machine_id, db_path=db_path)
    machine_maint = list_maintenance_records(limit=10, machine_id=machine_id, db_path=db_path)

    return jsonify({
        "machine": current_info,
        "total_points_available": int(len(df[df["machine_id"].astype(str) == str(machine_id)])),
        "filtered_points": int(len(g)),
        "plotted_points": int(len(g_plot)),
        "time_bounds": {
            "min": full_min_ts.strftime("%Y-%m-%d"),
            "max": full_max_ts.strftime("%Y-%m-%d"),
            "start_selected": g["timestamp"].min().strftime("%Y-%m-%d"),
            "end_selected": g["timestamp"].max().strftime("%Y-%m-%d"),
        },
        "capabilities": {
            "has_xy": has_xy,
            "has_fft": has_fft,
            "has_temperature": has_temp,
            "has_load": has_load,
            "has_rpm": has_rpm,
            "sampling_rate_hz": _clean_val(latest_row.get("sampling_rate_hz"), 0),
        },
        "series": {
            "timestamps": timestamps,
            "operating_hours": op_hours,
            "rms": ser("rms", 5),
            "rms_roll6": ser("rms_roll6", 5),
            "rms_roll18": ser("rms_roll18", 5),
            "rms_roll36": ser("rms_roll36", 5),
            "rms_roc_1h": ser("rms_roc_1h", 6),
            "std": ser("std", 5),
            "variance": ser("variance", 6),
            "peak_to_peak": ser("peak_to_peak", 4),
            "crest_factor": ser("crest_factor", 3),
            "skewness": ser("skewness", 3),
            "kurtosis": ser("kurtosis", 3),
            "rms_x": ser("rms_x", 5),
            "rms_y": ser("rms_y", 5),
            "kurtosis_x": ser("kurtosis_x", 3),
            "kurtosis_y": ser("kurtosis_y", 3),
            "spectral_energy": ser("spectral_energy", 6),
            "spectral_centroid_hz": ser("spectral_centroid_hz", 1),
            "dominant_freq_hz": ser("dominant_freq_hz", 1),
            "band_low_energy": ser("band_low_energy", 6),
            "band_mid_energy": ser("band_mid_energy", 6),
            "band_high_energy": ser("band_high_energy", 6),
            "band_vhf_energy": ser("band_vhf_energy", 6),
            "bpfo_amp": ser("bpfo_amp", 5),
            "bpfi_amp": ser("bpfi_amp", 5),
            "bsf_amp": ser("bsf_amp", 5),
            "ftf_amp": ser("ftf_amp", 5),
            "health_index": ser("health_index", 1),
            "failure_prob_pct": [round(x * 100.0, 1) if x is not None else None for x in ser("failure_prob", 4)],
            "rul_hours": ser("rul_hours", 1),
            "rul_low": ser("rul_low", 1),
            "rul_high": ser("rul_high", 1),
            "true_rul_hours": ser("true_rul_hours", 1),
            "abnormal_vibration": [int(x or 0) for x in ser("abnormal_vibration", 0)],
            "rpm": ser("rpm", 0),
            "radial_load_lbs": ser("radial_load_lbs", 0),
            "temperature": ser("temperature", 1),
        },
        "comparison": comparison,
        "abnormal_count": int(len(abn_df)),
        "abnormal_events": abnormal_events,
        "alerts": machine_alerts,
        "maintenance_history": machine_maint,
        "rul_limitations": (
            "RUL is predicted by a separate regression model trained on the 4 confirmed run-to-failure IMS bearings "
            "(capped at 120 operating hours). For survived/right-censored bearings, no ground-truth failure endpoint exists, "
            "so RUL estimates reflect similarity to early-stage bearing behavior rather than a guaranteed remaining life."
        ),
    })


# ------------------------------------------------------------------
# Section 3: Inspection Planner & Maintenance API
# ------------------------------------------------------------------
@bp.get("/api/inspections")
def api_list_inspections():
    db_path = current_app.config["DB_PATH"]
    items = list_inspections(
        status=request.args.get("status") or None,
        priority=request.args.get("priority") or None,
        search=request.args.get("search") or None,
        db_path=db_path,
    )
    all_items = list_inspections(db_path=db_path)
    return jsonify({
        "inspections": items,
        "counts": {
            "total": len(all_items),
            "pending": sum(1 for x in all_items if x["status"] == "Pending"),
            "scheduled": sum(1 for x in all_items if x["status"] == "Scheduled"),
            "in_progress": sum(1 for x in all_items if x["status"] == "In Progress"),
            "completed": sum(1 for x in all_items if x["status"] == "Completed"),
            "overdue": sum(1 for x in all_items if x["status"] == "Overdue"),
            "critical": sum(1 for x in all_items if x["priority"] == "Critical" and x["status"] != "Completed"),
        },
        "maintenance_history": list_maintenance_records(limit=20, db_path=db_path),
        "audit_log": list_audit_log(limit=20, db_path=db_path),
    })


@bp.post("/api/inspections")
def api_create_inspection():
    data = request.get_json(silent=True) or {}
    try:
        # Attach latest risk/RUL automatically if machine exists
        df = _ensure_loaded()
        if df is not None and not df.empty and data.get("machine_id"):
            m_sub = df[df["machine_id"].astype(str) == str(data["machine_id"])]
            if not m_sub.empty:
                last = m_sub.iloc[-1]
                data.setdefault("machine_label", str(last.get("machine_label") or data["machine_id"]))
                data.setdefault("risk_score", _clean_val(last.get("failure_prob"), 4))
                data.setdefault("rul_hours", _clean_val(last.get("rul_hours"), 1))
        created = create_inspection(data, db_path=current_app.config["DB_PATH"])
        return jsonify(created), 201
    except ValueError as exc:
        return jsonify(error=str(exc)), 400


@bp.put("/api/inspections/<int:inspection_id>")
def api_update_inspection(inspection_id):
    data = request.get_json(silent=True) or {}
    try:
        updated = update_inspection(inspection_id, data, db_path=current_app.config["DB_PATH"])
        if not updated:
            return jsonify(error="Inspection record not found"), 404
        return jsonify(updated)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400


@bp.delete("/api/inspections/<int:inspection_id>")
def api_delete_inspection(inspection_id):
    ok = delete_inspection(inspection_id, db_path=current_app.config["DB_PATH"])
    if not ok:
        return jsonify(error="Inspection record not found"), 404
    return jsonify({"deleted": True, "id": inspection_id})


@bp.post("/api/maintenance")
def api_add_maintenance():
    data = request.get_json(silent=True) or {}
    try:
        rec = add_maintenance_record(data, db_path=current_app.config["DB_PATH"])
        return jsonify(rec), 201
    except ValueError as exc:
        return jsonify(error=str(exc)), 400


@bp.route("/api/log", methods=["GET", "POST"])
def api_audit_log():
    db_path = current_app.config["DB_PATH"]
    if request.method == "POST":
        j = request.get_json(silent=True) or {}
        try:
            rows = add_audit_log(
                machine_id=j.get("machine", j.get("machine_id", "")),
                data_date=j.get("date", j.get("data_date", "")),
                decision=j.get("decision", ""),
                reason=j.get("reason", ""),
                db_path=db_path,
            )
            return jsonify(rows), 201
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
    return jsonify(list_audit_log(limit=25, db_path=db_path))


# ------------------------------------------------------------------
# Alerts API
# ------------------------------------------------------------------
@bp.get("/api/alerts")
def api_alerts():
    db_path = current_app.config["DB_PATH"]
    return jsonify({
        "alerts": get_alerts(
            limit=int(request.args.get("limit", 150)),
            machine_id=request.args.get("machine_id") or None,
            severity=request.args.get("severity") or None,
            include_ack=request.args.get("include_ack", "true").lower() != "false",
            read_state=request.args.get("read_state") or None,
            search=request.args.get("search") or None,
            db_path=db_path,
        ),
        "unread_count": get_unread_alert_count(db_path=db_path),
        "thresholds": get_thresholds(db_path=db_path),
    })


@bp.post("/api/alerts/<int:alert_id>/read")
def api_read_alert(alert_id):
    ok = mark_alert_read(alert_id, db_path=current_app.config["DB_PATH"])
    if not ok:
        return jsonify(error="Alert not found"), 404
    return jsonify({"read": True, "id": alert_id, "unread_count": get_unread_alert_count(current_app.config["DB_PATH"])})


@bp.post("/api/alerts/read-all")
def api_read_all_alerts():
    changed = mark_all_alerts_read(db_path=current_app.config["DB_PATH"])
    return jsonify({"marked": changed, "unread_count": 0})


@bp.post("/api/alerts/<int:alert_id>/ack")
def api_ack_alert(alert_id):
    ok = acknowledge_alert(alert_id, db_path=current_app.config["DB_PATH"])
    if not ok:
        return jsonify(error="Alert not found"), 404
    return jsonify({"acknowledged": True, "id": alert_id, "unread_count": get_unread_alert_count(current_app.config["DB_PATH"])})


# ------------------------------------------------------------------
# Settings (Configurable Risk Thresholds), Scenarios, Insights, Excel
# ------------------------------------------------------------------
@bp.get("/api/settings/thresholds")
def api_get_thresholds():
    return jsonify({"thresholds": get_thresholds(db_path=current_app.config["DB_PATH"])})


@bp.put("/api/settings/thresholds")
def api_save_thresholds():
    body = request.get_json(silent=True) or {}
    try:
        saved = save_thresholds(body, db_path=current_app.config["DB_PATH"])
        return jsonify({"thresholds": saved, "saved": True})
    except (ValueError, TypeError) as exc:
        return jsonify(error=str(exc)), 400


@bp.get("/api/scenarios")
def api_all_scenarios():
    return jsonify({"scenarios": list_saved_scenarios(machine_id=request.args.get("machine_id") or None, db_path=current_app.config["DB_PATH"])})


@bp.put("/api/scenarios/<int:scenario_id>")
def api_rename_scenario(scenario_id):
    body = request.get_json(silent=True) or {}
    try:
        ok = rename_scenario(scenario_id, body.get("scenario_name", ""), db_path=current_app.config["DB_PATH"])
        if not ok:
            return jsonify(error="Scenario not found"), 404
        return jsonify({"updated": True, "id": scenario_id})
    except ValueError as exc:
        return jsonify(error=str(exc)), 400


@bp.delete("/api/scenarios/<int:scenario_id>")
def api_delete_scenario(scenario_id):
    ok = delete_scenario(scenario_id, db_path=current_app.config["DB_PATH"])
    if not ok:
        return jsonify(error="Scenario not found"), 404
    return jsonify({"deleted": True, "id": scenario_id})


@bp.get("/api/insights")
def api_insights():
    df, machines, alerts, inspections, maint = _current_fleet_bundle()
    engine = _state()["engine"]
    db_path = current_app.config["DB_PATH"]
    risk = compute_risk_ranking(machines, df, alerts, rul_cap=engine.rul_cap_hours)
    drift = compute_drift_report(df, dataset_meta=_state()["dataset_meta"], db_path=db_path)
    cost = compute_cost_analysis(machines, db_path=db_path)
    return jsonify(build_operational_insights(machines, risk["rankings"], inspections, maint, alerts, engine.eval_results, drift, cost))


@bp.get("/api/lifecycle")
def api_lifecycle():
    """Overview of degradation stages & RUL across all monitored bearings."""
    _, machines, _, _, _ = _current_fleet_bundle()
    out = []
    for m in machines:
        st = classify_degradation_stage(m.get("health_index"), m.get("failure_prob"), m.get("rul_hours"))
        out.append({**m, "degradation_stage": st})
    out.sort(key=lambda x: (x["rul_hours"] if x.get("rul_hours") is not None else 9999))
    stage_order = ["Healthy", "Early degradation", "Moderate degradation", "Severe degradation", "Near failure"]
    counts = {s: sum(1 for x in out if x["degradation_stage"] == s) for s in stage_order}
    return jsonify({
        "machines": out,
        "stage_counts": [{"stage": s, "count": counts[s]} for s in stage_order],
        "methodology": (
            "Near failure: RUL ≤ 12h OR Prob ≥ 80% OR HI ≤ 20 | "
            "Severe: RUL ≤ 24h OR Prob ≥ 65% OR HI ≤ 40 | "
            "Moderate: RUL ≤ 48h OR Prob ≥ 35% OR HI ≤ 65 | "
            "Early: Prob ≥ 15% OR HI ≤ 85 | Healthy: otherwise."
        ),
    })


@bp.get("/api/reports/maintenance.pdf")
def report_maintenance_pdf():
    _, machines, _, inspections, maint = _current_fleet_bundle()
    cost = compute_cost_analysis(machines, db_path=current_app.config["DB_PATH"])
    pdf = build_maintenance_pdf(inspections, maint, cost=cost)
    return Response(pdf, mimetype="application/pdf", headers={"Content-Disposition": 'attachment; filename="maintenance_operations_report.pdf"'})


@bp.get("/api/reports/workbook.xlsx")
def report_excel_workbook():
    df, machines, alerts, inspections, _ = _current_fleet_bundle()
    engine = _state()["engine"]
    risk = compute_risk_ranking(machines, df, alerts, rul_cap=engine.rul_cap_hours)
    data = build_excel_workbook(machines, risk["rankings"], inspections, alerts)
    return Response(
        data,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="workshop_forecaster_report.xlsx"'},
    )


@bp.get("/api/global-search")
def api_global_search():
    q = (request.args.get("q") or "").strip().lower()
    if not q:
        return jsonify({"results": []})
    _, machines, alerts, inspections, _ = _current_fleet_bundle()
    hits = []
    for m in machines:
        if q in m["machine_id"].lower() or q in m["machine_label"].lower() or q in m["defect_type"].lower():
            hits.append({"kind": "Machine", "id": m["machine_id"], "title": m["machine_label"], "sub": f"{m['status']} • {m['failure_prob_pct']}% prob", "section": "observatory", "machine_id": m["machine_id"]})
    for a in alerts[:60]:
        if q in a["message"].lower() or q in a["machine_id"].lower() or q in a["alert_type"].lower():
            hits.append({"kind": "Alert", "id": str(a["id"]), "title": f"{a['severity']}: {a['machine_id']}", "sub": a["message"][:70], "section": "risk", "machine_id": a["machine_id"]})
    for i in inspections[:40]:
        if q in i["machine_id"].lower() or q in (i.get("technician") or "").lower() or q in (i.get("notes") or "").lower():
            hits.append({"kind": "Inspection", "id": str(i["id"]), "title": f"{i['machine_id']} ({i['status']})", "sub": f"{i['priority']} • {i['technician']}", "section": "maintenance", "machine_id": i["machine_id"]})
    return jsonify({"results": hits[:12]})


# ------------------------------------------------------------------
# Section 4: Model Performance API
# ------------------------------------------------------------------
@bp.get("/api/results")
def api_model_results():
    engine = _state()["engine"]
    if not engine.eval_results:
        return jsonify({"ready": False, "error": "Models have not been evaluated yet. Run scripts/train_models.py."}), 404
    payload = dict(engine.eval_results)
    payload["ready"] = True
    payload["feature_labels"] = FEATURE_LABELS
    with db_session(current_app.config["DB_PATH"]) as con:
        hist = con.execute("SELECT * FROM model_training_history ORDER BY id DESC LIMIT 20").fetchall()
        payload["training_history"] = [dict(h) for h in hist]
    payload["model_versions"] = [
        {
            "version": "v2.0",
            "role": "Failure Classifier",
            "algorithm": engine.clf_name,
            "dataset": st_name if (st_name := (_state()["dataset_meta"] or {}).get("name")) else "NASA IMS",
            "trained_at": (engine.clf_bundle or {}).get("trained_at", "—"),
            "status": "Active" if engine.clf_bundle else "Missing",
        },
        {
            "version": "v2.0",
            "role": "RUL Regressor",
            "algorithm": engine.rul_name,
            "dataset": (_state()["dataset_meta"] or {}).get("name", "NASA IMS"),
            "trained_at": (engine.rul_bundle or {}).get("trained_at", "—"),
            "status": "Active" if engine.rul_bundle else "Missing",
        },
    ]
    return jsonify(payload)


# ------------------------------------------------------------------
# Section 5: Upload & Dataset Management API
# ------------------------------------------------------------------
@bp.get("/api/datasets")
def api_list_datasets():
    return jsonify({
        "datasets": list_datasets(db_path=current_app.config["DB_PATH"]),
        "max_upload_mb": round(MAX_CONTENT_LENGTH / (1024 * 1024), 1),
    })


@bp.post("/api/datasets/activate/<int:dataset_id>")
def api_activate_dataset(dataset_id):
    db_path = current_app.config["DB_PATH"]
    if not set_active_dataset(dataset_id, db_path=db_path):
        return jsonify(error="Dataset not found"), 404
    _load_active_dataset_into_state(current_app, dataset_id=dataset_id)
    return jsonify({"activated": True, "active_dataset": _state()["dataset_meta"]})


@bp.post("/api/upload/validate")
def api_upload_validate():
    if "file" not in request.files:
        return jsonify({"valid": False, "errors": ["No file part in request."]}), 400
    f = request.files["file"]
    if not f or not f.filename:
        return jsonify({"valid": False, "errors": ["Please select a file before validating."]}), 400
    raw_bytes = f.read()
    report = validate_upload_bytes(raw_bytes, f.filename)
    return jsonify(report), (200 if report["valid"] else 400)


@bp.post("/api/upload/process")
def api_upload_process():
    body = request.get_json(silent=True) or {}
    token = str(body.get("token", "")).strip()
    custom_name = str(body.get("name", "")).strip()
    if not token:
        return jsonify(error="Validation token is required. Validate a file first."), 400
    try:
        res = commit_staged_upload(token, custom_name=custom_name or None)
        df = res["df"]
        ds_id = register_dataset(
            name=res["display_name"],
            filename=res["processed_filename"],
            source_type="uploaded_csv",
            schema_type=res["schema_type"],
            row_count=len(df),
            machine_count=int(df["machine_id"].nunique()),
            start_time=df["timestamp"].min().strftime("%Y-%m-%d %H:%M:%S"),
            end_time=df["timestamp"].max().strftime("%Y-%m-%d %H:%M:%S"),
            columns=list(df.columns),
            validation={"valid": True, "original_filename": res["original_filename"]},
            notes=f"Uploaded CSV processed ({res['schema_type']}).",
            is_active=True,
            db_path=current_app.config["DB_PATH"],
        )
        _load_active_dataset_into_state(current_app, force_path=res["processed_path"], dataset_id=ds_id)
        scored = _state()["scored_df"]
        # Record drift snapshot automatically & raise deduplicated drift/quality alerts
        drift_snap = compute_drift_report(scored, dataset_meta=_state()["dataset_meta"], db_path=current_app.config["DB_PATH"], record_history=True)
        if drift_snap.get("available") and drift_snap.get("severity") in ("Moderate", "High"):
            sync_system_alert(
                dataset_id=ds_id, machine_id="FLEET", alert_type="model_drift",
                severity="Critical" if drift_snap["severity"] == "High" else "Warning",
                message=f"Input feature drift detected ({drift_snap['severity']}, PSI={drift_snap['overall_psi']}) on uploaded dataset '{res['display_name']}'.",
                recommended_action=drift_snap["recommendation"],
                metric_value=drift_snap["overall_psi"], threshold_value=0.10,
                db_path=current_app.config["DB_PATH"],
            )
        if drift_snap.get("available") and abs(drift_snap.get("missing_rate_delta_pct", 0)) >= 5.0:
            sync_system_alert(
                dataset_id=ds_id, machine_id="FLEET", alert_type="data_quality",
                severity="Warning",
                message=f"Missing-value rate shifted by {drift_snap['missing_rate_delta_pct']:+.1f}% vs reference training data.",
                recommended_action="Inspect sensor completeness and feature coverage in Upload → Dataset Quality CSV.",
                metric_value=drift_snap["missing_rate_delta_pct"], threshold_value=5.0,
                db_path=current_app.config["DB_PATH"],
            )
        latest = scored.groupby("machine_id", sort=False).tail(1)
        engine = _state()["engine"]
        summary_rows = [_serialize_machine_row(r, engine) for _, r in latest.iterrows()]
        return jsonify({
            "success": True,
            "dataset": _state()["dataset_meta"],
            "machines": summary_rows,
            "drift": {"severity": drift_snap.get("severity"), "overall_psi": drift_snap.get("overall_psi")},
            "message": f"Processed {len(df)} rows across {len(summary_rows)} machine(s), refreshed predictions & updated drift monitor.",
        })
    except (FileNotFoundError, ValueError) as exc:
        return jsonify(error=str(exc)), 400
    except Exception as exc:
        return jsonify(error=f"Processing failed: {exc}"), 500


# Direct single-step upload endpoint (for backward API compatibility & simple scripted scoring)
@bp.post("/api/upload")
def api_upload_direct():
    if "file" not in request.files:
        return jsonify(error="No file uploaded."), 400
    f = request.files["file"]
    raw_bytes = f.read()
    report = validate_upload_bytes(raw_bytes, f.filename)
    if not report["valid"]:
        return jsonify(error=" | ".join(report["errors"]), report=report), 400
    try:
        res = commit_staged_upload(report["token"], custom_name=f.filename)
        df = res["df"]
        engine = _state()["engine"]
        scored = engine.score_dataframe(df, use_oof_if_present=False)
        last = scored.groupby("machine_id", sort=False).tail(1)
        return jsonify({
            "success": True,
            "validation": report,
            "machines": [_serialize_machine_row(r, engine) for _, r in last.iterrows()],
        })
    except Exception as exc:
        return jsonify(error=str(exc)), 400


# ------------------------------------------------------------------
# Advanced Analytics APIs: Risk Ranking, Digital Twin, What-If,
# Cost Analysis, Model Drift, Timeline, Comparison & AI Assistant
# ------------------------------------------------------------------
def _current_fleet_bundle():
    df = _ensure_loaded()
    engine = _state()["engine"]
    db_path = current_app.config["DB_PATH"]
    if df is None or df.empty:
        return df, [], [], [], []
    latest = df.groupby("machine_id", sort=False).tail(1)
    machines = [_serialize_machine_row(r, engine) for _, r in latest.iterrows()]
    alerts = get_alerts(limit=300, db_path=db_path)
    inspections = list_inspections(db_path=db_path)
    maint = list_maintenance_records(limit=100, db_path=db_path)
    return df, machines, alerts, inspections, maint


@bp.get("/api/risk-ranking")
def api_risk_ranking():
    df, machines, alerts, _, _ = _current_fleet_bundle()
    engine = _state()["engine"]
    return jsonify(compute_risk_ranking(machines, df, alerts, rul_cap=engine.rul_cap_hours))


@bp.get("/api/machine/<machine_id>/twin")
def api_digital_twin(machine_id):
    df = _ensure_loaded()
    engine = _state()["engine"]
    if df is None or df.empty:
        return jsonify(error="No dataset loaded"), 404
    sub = df[df["machine_id"].astype(str) == str(machine_id)].sort_values("timestamp")
    if sub.empty:
        return jsonify(error=f"Unknown machine: {machine_id}"), 404
    bstats = engine.clf_bundle.get("baseline_stats", {}) if engine.clf_bundle else {}
    return jsonify(build_digital_twin_state(sub.iloc[-1], baseline_stats=bstats))


@bp.get("/api/machine/<machine_id>/timeline")
def api_machine_timeline(machine_id):
    df = _ensure_loaded()
    db_path = current_app.config["DB_PATH"]
    if df is None or df.empty:
        return jsonify({"events": []})
    sub = df[df["machine_id"].astype(str) == str(machine_id)].sort_values("timestamp")
    if sub.empty:
        return jsonify(error=f"Unknown machine: {machine_id}"), 404
    alerts = get_alerts(limit=100, machine_id=machine_id, db_path=db_path)
    insps = [i for i in list_inspections(db_path=db_path) if str(i["machine_id"]) == str(machine_id)]
    maint = list_maintenance_records(limit=50, machine_id=machine_id, db_path=db_path)
    events = build_event_timeline(
        sub, alerts, insps, maint,
        category_filter=request.args.get("category") or None,
        start_q=request.args.get("start") or None,
        end_q=request.args.get("end") or None,
    )
    return jsonify({"machine_id": machine_id, "events": events})


@bp.post("/api/machine/<machine_id>/what-if")
def api_what_if(machine_id):
    df = _ensure_loaded()
    engine = _state()["engine"]
    if df is None or df.empty:
        return jsonify(error="No dataset loaded"), 404
    sub = df[df["machine_id"].astype(str) == str(machine_id)].sort_values("timestamp")
    if sub.empty:
        return jsonify(error=f"Unknown machine: {machine_id}"), 404
    params = request.get_json(silent=True) or {}
    try:
        res = run_what_if_simulation(
            sub.iloc[-1], engine, params,
            db_path=current_app.config["DB_PATH"],
            save_record=bool(params.get("save", True)),
        )
        return jsonify(res)
    except Exception as exc:
        return jsonify(error=str(exc)), 400


@bp.get("/api/machine/<machine_id>/scenarios")
def api_saved_scenarios(machine_id):
    return jsonify({"scenarios": list_saved_scenarios(machine_id=machine_id, db_path=current_app.config["DB_PATH"])})


@bp.get("/api/compare")
def api_compare():
    ids_q = request.args.get("ids", "")
    ids = [x.strip() for x in ids_q.split(",") if x.strip()]
    df, machines, alerts, _, maint = _current_fleet_bundle()
    engine = _state()["engine"]
    if df is None or df.empty:
        return jsonify(error="No dataset loaded"), 404
    risk = compute_risk_ranking(machines, df, alerts, rul_cap=engine.rul_cap_hours)
    risk_map = {r["machine_id"]: r for r in risk["rankings"]}
    try:
        return jsonify(compare_machines(df, ids, alerts, maint, risk_lookup=risk_map))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400


@bp.get("/api/cost-analysis")
def api_cost_analysis():
    _, machines, _, _, _ = _current_fleet_bundle()
    return jsonify(compute_cost_analysis(machines, db_path=current_app.config["DB_PATH"]))


@bp.put("/api/cost-settings")
def api_save_cost_settings():
    data = request.get_json(silent=True) or {}
    try:
        save_cost_settings(data, db_path=current_app.config["DB_PATH"])
        _, machines, _, _, _ = _current_fleet_bundle()
        return jsonify(compute_cost_analysis(machines, db_path=current_app.config["DB_PATH"]))
    except (ValueError, TypeError) as exc:
        return jsonify(error=str(exc)), 400


@bp.get("/api/drift")
def api_drift():
    df = _ensure_loaded()
    st = _state()
    record = request.args.get("record", "false").lower() == "true"
    rep = compute_drift_report(df, dataset_meta=st["dataset_meta"], db_path=current_app.config["DB_PATH"], record_history=record)
    return jsonify(rep)


@bp.get("/api/assistant/suggestions")
def api_assistant_suggestions():
    try:
        df, machines, alerts, _, _ = _current_fleet_bundle()
        engine = _state()["engine"]
        rankings = compute_risk_ranking(machines, df, alerts, rul_cap=engine.rul_cap_hours)["rankings"] if machines else []
        return jsonify({"suggestions": build_suggested_questions(machines, rankings)})
    except Exception:
        current_app.logger.exception("Failed to build assistant suggestions")
        return jsonify({"suggestions": build_suggested_questions([], [])})


@bp.post("/api/assistant")
def api_assistant():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error="Invalid JSON request body. Expected {\"question\": \"...\"}."), 400
    raw_q = body.get("question", "")
    if not isinstance(raw_q, str):
        return jsonify(error="Question must be a text string."), 400
    question = raw_q.strip()
    if not question:
        return jsonify(error="Please enter a question."), 400
    if len(question) > 1000:
        return jsonify(error="Question is too long (maximum 1,000 characters)."), 400

    try:
        df, machines, alerts, inspections, maint_records = _current_fleet_bundle()
        st = _state()
        engine = st["engine"]
        db_path = current_app.config["DB_PATH"]
        rankings = compute_risk_ranking(machines, df, alerts, rul_cap=engine.rul_cap_hours)["rankings"] if machines else []
        drift = compute_drift_report(df, dataset_meta=st["dataset_meta"], db_path=db_path) if (df is not None and not df.empty) else None
        cost = compute_cost_analysis(machines, db_path=db_path) if machines else None
        ims_info = None
        if IMS_INFO_PATH.exists():
            try:
                ims_info = json.loads(IMS_INFO_PATH.read_text(encoding="utf-8"))
            except Exception:
                ims_info = None

        result = answer_question(
            question,
            machines,
            rankings,
            inspections,
            alerts,
            drift=drift,
            cost=cost,
            maintenance_records=maint_records,
            eval_results=engine.eval_results,
            dataset_meta=st["dataset_meta"],
            dataset_info=ims_info,
        )
        return jsonify(result)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except Exception:
        current_app.logger.exception("Unhandled error in /api/assistant")
        return jsonify(error="Unable to answer right now due to an internal error. Please try again."), 500


# ------------------------------------------------------------------
# Report Exports (PDF via ReportLab & CSV)
# ------------------------------------------------------------------
@bp.get("/api/reports/health.pdf")
def report_health_pdf():
    df, machines, alerts, _, _ = _current_fleet_bundle()
    engine = _state()["engine"]
    risk = compute_risk_ranking(machines, df, alerts, rul_cap=engine.rul_cap_hours)
    cost = compute_cost_analysis(machines, db_path=current_app.config["DB_PATH"])
    pdf = build_health_pdf(_state()["dataset_meta"], machines, risk["rankings"], alerts, cost=cost)
    return Response(pdf, mimetype="application/pdf", headers={"Content-Disposition": 'attachment; filename="machine_health_report.pdf"'})


@bp.get("/api/reports/predictions.csv")
def report_predictions_csv():
    df, machines, alerts, _, _ = _current_fleet_bundle()
    engine = _state()["engine"]
    risk = compute_risk_ranking(machines, df, alerts, rul_cap=engine.rul_cap_hours)
    rm = {r["machine_id"]: r for r in risk["rankings"]}
    headers = ["rank", "machine_id", "experiment", "status", "risk_score", "failure_prob_pct", "horizon_hours", "health_index", "rms", "defect_type", "main_contributor"]
    rows = [
        [rm.get(m["machine_id"], {}).get("rank"), m["machine_id"], m["experiment"], m["status"],
         rm.get(m["machine_id"], {}).get("risk_score"), m["failure_prob_pct"], m["horizon_hours"],
         m["health_index"], m["rms"], m["defect_type"], rm.get(m["machine_id"], {}).get("main_contributor")]
        for m in machines
    ]
    return Response(generate_csv_bytes(headers, rows), mimetype="text/csv", headers={"Content-Disposition": 'attachment; filename="failure_predictions_report.csv"'})


@bp.get("/api/reports/rul.csv")
def report_rul_csv():
    _, machines, _, _, _ = _current_fleet_bundle()
    headers = ["machine_id", "experiment", "status", "rul_hours", "rul_low_80ci", "rul_high_80ci", "rul_std", "health_index", "operating_hours", "failed_bearing"]
    rows = [
        [m["machine_id"], m["experiment"], m["status"], m["rul_hours"], m["rul_low"], m["rul_high"],
         m["rul_std"], m["health_index"], m["operating_hours"], m["failed_bearing"]]
        for m in sorted(machines, key=lambda x: x["rul_hours"] if x["rul_hours"] is not None else 9999)
    ]
    return Response(generate_csv_bytes(headers, rows), mimetype="text/csv", headers={"Content-Disposition": 'attachment; filename="rul_report.csv"'})


@bp.get("/api/reports/inspections.csv")
def report_inspections_csv():
    items = list_inspections(db_path=current_app.config["DB_PATH"])
    headers = ["id", "machine_id", "priority", "status", "technician", "suggested_date", "scheduled_date", "risk_score", "rul_hours", "recommended_action", "notes", "completed_at"]
    rows = [[i.get(h) for h in headers] for i in items]
    return Response(generate_csv_bytes(headers, rows), mimetype="text/csv", headers={"Content-Disposition": 'attachment; filename="inspection_schedule.csv"'})


@bp.get("/api/reports/models.pdf")
def report_models_pdf():
    engine = _state()["engine"]
    if not engine.eval_results:
        return jsonify(error="No model evaluation available."), 404
    drift = compute_drift_report(_ensure_loaded(), dataset_meta=_state()["dataset_meta"], db_path=current_app.config["DB_PATH"])
    pdf = build_model_performance_pdf(engine.eval_results, drift=drift)
    return Response(pdf, mimetype="application/pdf", headers={"Content-Disposition": 'attachment; filename="model_performance_report.pdf"'})


@bp.get("/api/reports/dataset-quality.csv")
def report_dataset_quality_csv():
    df = _ensure_loaded()
    meta = _state()["dataset_meta"] or {}
    headers = ["column", "dtype", "total_rows", "missing_count", "missing_pct", "mean", "std", "min", "max"]
    rows = []
    if df is not None and not df.empty:
        for c in df.columns:
            miss = int(df[c].isna().sum())
            is_num = pd.api.types.is_numeric_dtype(df[c])
            rows.append([
                c, str(df[c].dtype), len(df), miss, round(miss / len(df) * 100.0, 2),
                _clean_val(df[c].mean(), 5) if is_num else "",
                _clean_val(df[c].std(), 5) if is_num else "",
                _clean_val(df[c].min(), 5) if is_num else "",
                _clean_val(df[c].max(), 5) if is_num else "",
            ])
    fname = f"dataset_quality_{meta.get('id', 'active')}.csv"
    return Response(generate_csv_bytes(headers, rows), mimetype="text/csv", headers={"Content-Disposition": f'attachment; filename="{fname}"'})


@bp.get("/api/reports/comparison.pdf")
def report_comparison_pdf():
    ids = [x.strip() for x in request.args.get("ids", "").split(",") if x.strip()]
    df, machines, alerts, _, maint = _current_fleet_bundle()
    risk = compute_risk_ranking(machines, df, alerts, rul_cap=_state()["engine"].rul_cap_hours)
    try:
        comp = compare_machines(df, ids, alerts, maint, risk_lookup={r["machine_id"]: r for r in risk["rankings"]})
        pdf = build_comparison_pdf(comp)
        return Response(pdf, mimetype="application/pdf", headers={"Content-Disposition": 'attachment; filename="machine_comparison_report.pdf"'})
    except ValueError as exc:
        return jsonify(error=str(exc)), 400


@bp.get("/api/reports/comparison.csv")
def report_comparison_csv():
    ids = [x.strip() for x in request.args.get("ids", "").split(",") if x.strip()]
    df, machines, alerts, _, maint = _current_fleet_bundle()
    risk = compute_risk_ranking(machines, df, alerts, rul_cap=_state()["engine"].rul_cap_hours)
    try:
        comp = compare_machines(df, ids, alerts, maint, risk_lookup={r["machine_id"]: r for r in risk["rankings"]})
        headers = ["machine_id", "status", "risk_rank", "risk_score", "failure_prob_pct", "rul_hours", "health_index", "rms", "kurtosis", "alert_count", "maintenance_count", "defect_type"]
        rows = [[m.get(h) for h in headers] for m in comp["machines"]]
        return Response(generate_csv_bytes(headers, rows), mimetype="text/csv", headers={"Content-Disposition": 'attachment; filename="machine_comparison_report.csv"'})
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
