"""AI Maintenance Assistant grounded strictly in live application data.

Features:
- Structured, collision-free intent classification over live SQLite & ML state.
- Dynamic machine-ID discovery (zero hardcoded machine IDs).
- Unknown-machine detection with helpful list of active assets.
- Accurate model performance, RUL regression, PSI drift, dataset, and limitation answers.
- Optional OpenAI integration via OPENAI_API_KEY env var with strict timeout,
  response validation, and graceful fallback to the local deterministic data engine.
- Never fabricates readings/predictions and never exposes API keys or credentials.
"""
import json
import logging
import os
import re
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)

# Patterns that look like machine/bearing identifiers for unknown-asset detection
_MACHINE_TOKEN_RE = re.compile(r"\b(?:T\d+_B\d+|M\d{1,5}|B\d{1,3}|ASSET[_-]?\d+|MACHINE[_-]?\d+)\b", re.IGNORECASE)
_STOP_TOKENS = {"M1", "M2", "M3", "B1", "B2", "B3", "B4"}


def _safe_num(v, default=None):
    if v is None:
        return default
    try:
        f = float(v)
        if f != f:  # NaN
            return default
        return f
    except (TypeError, ValueError):
        return default


def _fmt(v, suffix="", nd=1):
    n = _safe_num(v)
    if n is None:
        return "N/A"
    return f"{n:.{nd}f}{suffix}"


def _build_context_snapshot(machines, rankings, inspections, alerts, drift=None, cost=None,
                            maintenance_records=None, eval_results=None, dataset_meta=None):
    top_risk = [
        {
            "rank": r.get("rank"),
            "machine_id": r.get("machine_id"),
            "risk_score": r.get("risk_score"),
            "risk_category": r.get("risk_category"),
            "failure_prob_pct": r.get("failure_prob_pct"),
            "rul_hours": r.get("rul_hours"),
            "main_contributor": r.get("main_contributor"),
        }
        for r in (rankings[:6] if rankings else [])
    ]
    machine_brief = [
        {
            "machine_id": m.get("machine_id"),
            "label": m.get("machine_label"),
            "status": m.get("status"),
            "failure_prob_pct": m.get("failure_prob_pct"),
            "rul_hours": m.get("rul_hours"),
            "rul_low": m.get("rul_low"),
            "rul_high": m.get("rul_high"),
            "health_index": m.get("health_index"),
            "rms": m.get("rms"),
            "kurtosis": m.get("kurtosis"),
            "defect_type": m.get("defect_type"),
        }
        for m in machines[:20]
    ]
    pending = [
        {k: i.get(k) for k in ("machine_id", "priority", "status", "technician", "suggested_date", "scheduled_date")}
        for i in inspections
        if i.get("status") in ("Pending", "Scheduled", "In Progress", "Overdue")
    ][:10]
    open_alerts = [
        {k: a.get(k) for k in ("machine_id", "severity", "alert_type", "message")}
        for a in alerts
        if not a.get("acknowledged")
    ][:8]
    recent_maint = [
        {k: mr.get(k) for k in ("machine_id", "action_type", "performed_by", "cost", "performed_at")}
        for mr in (maintenance_records or [])[:6]
    ]
    eval_summary = None
    if eval_results and eval_results.get("classification"):
        c_best = eval_results["classification"].get("best_model")
        c_mod = next((m for m in eval_results["classification"].get("models", []) if m.get("model") == c_best), None)
        r_best = (eval_results.get("rul_regression") or {}).get("best_model")
        r_mod = next((m for m in (eval_results.get("rul_regression") or {}).get("models", []) if m.get("model") == r_best), None)
        eval_summary = {
            "classifier_best": c_best,
            "classifier_loeo": (c_mod or {}).get("loeo_cv"),
            "rul_best": r_best,
            "rul_lobo": {k: (r_mod or {}).get("lobo_cv", {}).get(k) for k in ("mae", "rmse", "r2")} if r_mod else None,
        }
    return {
        "dataset": {
            "name": (dataset_meta or {}).get("name"),
            "rows": (dataset_meta or {}).get("row_count"),
            "machines": (dataset_meta or {}).get("machine_count"),
            "start_time": (dataset_meta or {}).get("start_time"),
            "end_time": (dataset_meta or {}).get("end_time"),
        } if dataset_meta else None,
        "total_machines": len(machines),
        "counts": {
            "Critical": sum(1 for m in machines if m.get("status") == "Critical"),
            "Warning": sum(1 for m in machines if m.get("status") == "Warning"),
            "Healthy": sum(1 for m in machines if m.get("status") == "Healthy"),
        },
        "machines": machine_brief,
        "top_risk": top_risk,
        "open_inspections": pending,
        "open_alerts": open_alerts,
        "recent_maintenance": recent_maint,
        "model_evaluation": eval_summary,
        "drift_summary": {
            "severity": drift.get("severity"),
            "overall_psi": drift.get("overall_psi"),
            "drifted_features": drift.get("drifted_features_count"),
        } if drift and drift.get("available") else None,
        "cost_summary": {
            "currency": cost["settings"]["currency"],
            "preventive_total": cost["preventive"]["total_cost"],
            "corrective_total": cost["corrective"]["total_cost"],
            "potential_savings": cost["potential_savings_est"],
        } if cost and cost.get("settings") else None,
    }


def _find_mentioned_machines(q_upper, machines):
    hits = []
    seen = set()
    # Sort longest IDs first so T10_B1 matches before T1_B1 substrings
    for m in sorted(machines, key=lambda x: len(str(x.get("machine_id", ""))), reverse=True):
        mid = str(m.get("machine_id", "")).upper()
        if not mid or mid in seen:
            continue
        if re.search(rf"(?<![A-Z0-9_]){re.escape(mid)}(?![A-Z0-9_])", q_upper):
            hits.append(m)
            seen.add(mid)
    # Preserve order of appearance in user's question
    hits.sort(key=lambda m: q_upper.find(str(m.get("machine_id", "")).upper()))
    return hits


def _find_unknown_machine_ids(q_upper, machines):
    valid_ids = {str(m.get("machine_id", "")).upper() for m in machines}
    unknown = []
    for match in _MACHINE_TOKEN_RE.finditer(q_upper):
        tok = match.group(0).upper()
        if tok in valid_ids or tok in _STOP_TOKENS:
            continue
        # Ignore common non-machine tokens like "RUL", "PSI" (already excluded by regex)
        if tok not in unknown:
            unknown.append(tok)
    return unknown


def _has_any(text, phrases):
    return any(p in text for p in phrases)


def _format_machine_comparison(a, b, rank_map, focus=None):
    ra = rank_map.get(a["machine_id"], {})
    rb = rank_map.get(b["machine_id"], {})
    pa, pb = _safe_num(a.get("failure_prob_pct"), -1), _safe_num(b.get("failure_prob_pct"), -1)
    rula, rulb = _safe_num(a.get("rul_hours"), 99999), _safe_num(b.get("rul_hours"), 99999)
    hia, hib = _safe_num(a.get("health_index"), -1), _safe_num(b.get("health_index"), -1)
    ska, skb = _safe_num(ra.get("risk_score"), -1), _safe_num(rb.get("risk_score"), -1)

    riskier = a if (ska, pa) >= (skb, pb) else b
    lower_rul = a if rula <= rulb else b
    better_hi = a if hia >= hib else b

    lines = [
        f"### Comparison: {a['machine_id']} vs {b['machine_id']}",
        f"- **{a['machine_id']}** ({a.get('status', 'Unknown')}): Risk Score **{_fmt(ra.get('risk_score'), '/100')}** | "
        f"Failure Prob **{_fmt(a.get('failure_prob_pct'), '%')}** | RUL **{_fmt(a.get('rul_hours'), ' h')}** | "
        f"Health Index **{_fmt(a.get('health_index'), '/100')}** | RMS `{a.get('rms') if a.get('rms') is not None else 'N/A'}`",
        f"- **{b['machine_id']}** ({b.get('status', 'Unknown')}): Risk Score **{_fmt(rb.get('risk_score'), '/100')}** | "
        f"Failure Prob **{_fmt(b.get('failure_prob_pct'), '%')}** | RUL **{_fmt(b.get('rul_hours'), ' h')}** | "
        f"Health Index **{_fmt(b.get('health_index'), '/100')}** | RMS `{b.get('rms') if b.get('rms') is not None else 'N/A'}`",
    ]
    if focus == "rul":
        lines.append(f"**Lower RUL:** **{lower_rul['machine_id']}** ({_fmt(lower_rul.get('rul_hours'), ' h')} estimated remaining).")
    elif focus == "health":
        lines.append(f"**Better Health Index:** **{better_hi['machine_id']}** ({_fmt(better_hi.get('health_index'), '/100')}).")
    else:
        lines.append(
            f"**Summary:** **{riskier['machine_id']}** has the higher overall failure risk; "
            f"**{lower_rul['machine_id']}** has the lower RUL; **{better_hi['machine_id']}** has the better health index."
        )
    lines.append(f"**Recommended maintenance order:** Inspect **{riskier['machine_id']}** first.")
    return "\n".join(lines)


def _format_machine_detail(m, r, ql):
    mid = m["machine_id"]
    label = m.get("machine_label") or mid
    status = m.get("status", "Unknown")
    ev = m.get("evidence") or []

    # Targeted short answer when user specifically asks only for RUL, probability, or action
    if _has_any(ql, ("remaining useful life", "rul", "how long", "end of life", "eol")) and not _has_any(ql, ("explain", "why", "detail", "full", "indicator", "factor")):
        return (
            f"### Remaining Useful Life — {mid}\n"
            f"**{label} (`{mid}`)** ({status}) has an estimated RUL of **{_fmt(m.get('rul_hours'), ' operating hours')}** "
            f"(80% CI: {_fmt(m.get('rul_low'))}–{_fmt(m.get('rul_high'))} h).\n"
            f"- Estimated EOL timestamp: `{m.get('eol_estimate') or 'N/A'}`\n"
            f"- Health Index: **{_fmt(m.get('health_index'), '/100')}** | Failure Prob ({m.get('horizon_hours', 24):.0f}h): **{_fmt(m.get('failure_prob_pct'), '%')}**\n"
            f"- Note: RUL estimates are capped at 120 operating hours and reflect model predictions, not guaranteed physical life."
        )

    if _has_any(ql, ("probability", "likely to fail", "chance of failure")) and not _has_any(ql, ("explain", "why", "detail", "full", "indicator", "factor")):
        return (
            f"### Failure Probability — {mid}\n"
            f"**{label} (`{mid}`)** ({status}) has a predicted failure probability of **{_fmt(m.get('failure_prob_pct'), '%')}** "
            f"over the next **{m.get('horizon_hours', 24):.0f} operating hours**.\n"
            f"- Composite Risk Rank: **#{r.get('rank', '—')}** (Score **{_fmt(r.get('risk_score'), '/100')}**)\n"
            f"- Estimated RUL: **{_fmt(m.get('rul_hours'), ' h')}** | Health Index: **{_fmt(m.get('health_index'), '/100')}**\n"
            f"- Recommended Action: {r.get('recommended_action', 'Review live trends in Asset Observatory.')}"
        )

    if _has_any(ql, ("what action", "should i do", "recommend", "next step")) and not _has_any(ql, ("why", "explain", "indicator", "factor")):
        return (
            f"### Recommended Action — {mid}\n"
            f"- **Status:** {status} (Risk Rank **#{r.get('rank', '—')}**, Score **{_fmt(r.get('risk_score'), '/100')}**)\n"
            f"- **Action:** {r.get('recommended_action', 'Continue monitoring and inspect trends in Asset Observatory.')}\n"
            f"- **Main Risk Driver:** {r.get('main_contributor', 'N/A')}\n"
            f"- **Current Metrics:** Failure Prob **{_fmt(m.get('failure_prob_pct'), '%')}**, RUL **{_fmt(m.get('rul_hours'), ' h')}**, HI **{_fmt(m.get('health_index'), '/100')}**"
        )

    ev_lines = (
        "\n".join(
            f"- **{e['label']}:** `{e['value']}` ({e['z_score']:+.1f}σ vs baseline — {e['impact']})"
            for e in ev
        )
        if ev
        else "- No single vibration feature deviated beyond 0.75σ from the early baseline."
    )
    defect_note = f"- Documented Outcome / Mode: **{m.get('defect_type')}**\n" if m.get("defect_type") else ""
    temp_note = "N/A (not present in NASA IMS)" if not m.get("has_temperature") else f"{m.get('temperature')}°"
    return (
        f"### Asset Diagnostics — {label} (`{mid}`)\n"
        f"- **Health Status:** **{status}** (Risk Rank **#{r.get('rank', '—')}**, Score **{_fmt(r.get('risk_score'), '/100')}**)\n"
        f"- **Failure Probability (next {m.get('horizon_hours', 24):.0f}h):** **{_fmt(m.get('failure_prob_pct'), '%')}**\n"
        f"- **Estimated RUL:** **{_fmt(m.get('rul_hours'), ' h')}** (80% CI: {_fmt(m.get('rul_low'))}–{_fmt(m.get('rul_high'))} h)\n"
        f"- **Composite Health Index:** **{_fmt(m.get('health_index'), '/100')}** | RMS: `{m.get('rms') if m.get('rms') is not None else 'N/A'}` | Kurtosis: `{m.get('kurtosis') if m.get('kurtosis') is not None else 'N/A'}`\n"
        f"- **Temperature:** {temp_note} | Axes: {m.get('axes_available', 'N/A')}\n"
        f"{defect_note}"
        f"**Main Contributing Indicators:**\n{ev_lines}\n"
        f"**Recommended Action:** {r.get('recommended_action', 'Inspect trends and FFT envelope in Asset Observatory.')}"
    )


def _format_model_performance(eval_results):
    if not eval_results:
        return "Model evaluation results are not currently loaded. Run `scripts/train_models.py` to generate evaluation metrics."
    clf = eval_results.get("classification") or {}
    rul = eval_results.get("rul_regression") or {}
    c_best = clf.get("best_model", "N/A")
    r_best = rul.get("best_model", "N/A")

    lines = ["### Model Performance Summary (Verified Evaluation Results)"]
    if clf.get("models"):
        lines.append(f"**Failure Classification — Best: {c_best}** (3-fold Leave-One-Experiment-Out CV, {eval_results.get('dataset', {}).get('horizon_hours', 24):.0f}h horizon):")
        for m in clf["models"]:
            loeo = m.get("loeo_cv") or {}
            lines.append(
                f"- **{m['model']}**: Acc {_fmt((loeo.get('accuracy') or 0)*100, '%')} | "
                f"Prec {_fmt((loeo.get('precision') or 0)*100, '%')} | Rec {_fmt((loeo.get('recall') or 0)*100, '%')} | "
                f"F1 **{_fmt((loeo.get('f1') or 0)*100, '%')}** | ROC-AUC {_fmt(loeo.get('roc_auc'), '', 3)} | "
                f"PR-AUC **{_fmt(loeo.get('pr_auc'), '', 3)}** | FA {loeo.get('false_alarms', 'N/A')}"
            )
    if rul.get("models"):
        lines.append(f"**RUL Regression — Best: {r_best}** (4-fold Leave-One-Bearing-Out CV, 120h cap):")
        for m in rul["models"]:
            lobo = m.get("lobo_cv") or {}
            lines.append(
                f"- **{m['model']}**: MAE **{_fmt(lobo.get('mae'), ' h')}** | RMSE {_fmt(lobo.get('rmse'), ' h')} | R² {_fmt(lobo.get('r2'), '', 3)}"
            )
    lines.append("Note: Evaluation uses strict experiment/bearing-level splits to prevent temporal leakage.")
    return "\n".join(lines)


def _format_rul_model(eval_results):
    rul = (eval_results or {}).get("rul_regression") or {}
    if not rul.get("models"):
        return (
            "### RUL Regression Model\n"
            "Remaining Useful Life (RUL) is estimated by a separate regression model capped at **120 operating hours**. "
            "Detailed evaluation metrics are currently unavailable."
        )
    best = rul.get("best_model", "N/A")
    bm = next((m for m in rul["models"] if m.get("model") == best), {})
    lobo = bm.get("lobo_cv") or {}
    test = bm.get("test") or {}
    split_note = ((eval_results or {}).get("split_methodology") or {}).get("rul_regression", {}).get("cross_validation", "4-fold Leave-One-Bearing-Out CV")
    lines = [
        f"### RUL Regression Model — {best}",
        f"- **Validation Strategy:** {split_note}",
        f"- **LOBO CV Metrics:** MAE **{_fmt(lobo.get('mae'), ' h')}** | RMSE **{_fmt(lobo.get('rmse'), ' h')}** | R² **{_fmt(lobo.get('r2'), '', 3)}**",
        f"- **Holdout Test (T2_B1):** MAE {_fmt(test.get('mae'), ' h')} | RMSE {_fmt(test.get('rmse'), ' h')} | R² {_fmt(test.get('r2'), '', 3)}",
        f"- **Target Convention:** Piecewise-linear cap at **120 operating hours** (shutdown gaps > 30 min excluded).",
        "- **Important Limitation:** Trained on the **4 confirmed failed bearings** only; survived bearings are right-censored with no ground-truth failure endpoint.",
    ]
    return "\n".join(lines)


def _format_failure_prediction_explanation(eval_results):
    clf = (eval_results or {}).get("classification") or {}
    best = clf.get("best_model", "Random Forest")
    bm = next((m for m in clf.get("models", []) if m.get("model") == best), {})
    loeo = bm.get("loeo_cv") or {}
    sc = loeo.get("sustained_cost") or {}
    horizon = ((eval_results or {}).get("dataset") or {}).get("horizon_hours", 24)
    lines = [
        f"### Failure Prediction Model — {best}",
        f"- Estimates the probability that a bearing will reach failure within the next **{horizon:.0f} operating hours**.",
        f"- **LOEO CV Performance:** PR-AUC **{_fmt(loeo.get('pr_auc'), '', 3)}** | ROC-AUC **{_fmt(loeo.get('roc_auc'), '', 3)}** | F1 **{_fmt((loeo.get('f1') or 0)*100, '%')}**",
    ]
    if sc:
        lines.append(
            f"- **Event-Level Warning Check:** Warned **{sc.get('warned', '—')}/{sc.get('failures', '—')}** failures "
            f"({sc.get('missed', 0)} missed, {sc.get('false_alarm_days', '—')} false-alarm machine-days, "
            f"avg lead time **{_fmt(loeo.get('avg_lead_time_hours'), ' h')}**)."
        )
    lines.append("- Probabilities reflect statistical risk estimates for decision support, **not** failure certainty.")
    return "\n".join(lines)


def _format_dataset_info(dataset_meta, dataset_info, machines):
    lines = ["### Active Dataset Overview"]
    if dataset_meta:
        lines.append(f"- **Name:** {dataset_meta.get('name', 'Active Dataset')}")
        lines.append(f"- **Rows / Snapshots:** {int(dataset_meta.get('row_count') or 0):,} across **{dataset_meta.get('machine_count', len(machines))}** monitored asset(s)")
        lines.append(f"- **Time Span:** `{dataset_meta.get('start_time') or 'N/A'}` → `{dataset_meta.get('end_time') or 'N/A'}`")
        lines.append(f"- **Source / Schema:** `{dataset_meta.get('source_type', 'N/A')}` / `{dataset_meta.get('schema_type', 'N/A')}`")
    else:
        lines.append(f"- Active fleet currently contains **{len(machines)}** monitored asset(s).")

    if dataset_info and (dataset_meta or {}).get("source_type", "ims_real") == "ims_real":
        rig = dataset_info.get("rig_specs") or {}
        lines.append(
            f"- **Rig Specs:** {rig.get('bearing_model', 'Rexnord ZA-2115')}, "
            f"{rig.get('shaft_speed_rpm', 2000):.0f} RPM, {rig.get('radial_load_lbs', 6000):.0f} lbs load, "
            f"{rig.get('sampling_rate_hz', 20000):,} Hz ({rig.get('points_per_snapshot', 20480):,} pts/snapshot)."
        )
        lines.append(
            f"- **Confirmed Outcomes:** {dataset_info.get('failed_bearings_count', 4)} failed bearing(s), "
            f"{dataset_info.get('survived_bearings_count', 8)} survived (right-censored)."
        )
        lines.append(f"- **Temperature Stream:** {'Available' if rig.get('temperature_available') else 'N/A — absent from NASA IMS archive'}.")
    return "\n".join(lines)


def _format_dataset_limitations(dataset_info):
    lims = (dataset_info or {}).get("limitations") or [
        "Only 3 independent test-to-failure experiments (12 bearings total, 4 confirmed failures).",
        "Constant speed (2000 RPM) and constant radial load (6000 lbs); variable-load machines may behave differently.",
        "Dual-axis X/Y vibration exists only in Test 1; Tests 2 & 3 provide single-axis data.",
        "No temperature sensor measurements are included in the NASA IMS dataset.",
        "RUL regression targets are capped at 120 operating hours; survived bearings are right-censored.",
    ]
    lines = ["### NASA IMS Dataset Limitations"]
    for item in lims:
        lines.append(f"- {item}")
    lines.append("Note: Always validate models on local workshop data before relying on predictions in production.")
    return "\n".join(lines)


def _deterministic_answer(question, machines, rankings, inspections, alerts,
                          drift=None, cost=None, maintenance_records=None,
                          eval_results=None, dataset_meta=None, dataset_info=None):
    q = (question or "").strip()
    ql = re.sub(r"\s+", " ", q.lower())
    qu = q.upper()
    rank_map = {r["machine_id"]: r for r in (rankings or [])}

    def reply(answer, refs=None, intent="general"):
        return {
            "answer": answer,
            "machines_referenced": list(dict.fromkeys(refs or [])),
            "mode": "local_data_engine",
            "mode_label": "Local Data Engine",
            "intent": intent,
        }

    # --- Guard: Model / Dataset / PSI conceptual questions work even with no active dataset ---
    if _has_any(ql, ("explain psi", "what is psi", "population stability", "psi threshold")):
        psi_text = ""
        if drift and drift.get("available"):
            psi_text = (
                f"\n**Current Active Dataset PSI:** **{drift['overall_psi']}** (**{drift['severity']}** severity, "
                f"{drift['drifted_features_count']} shifted feature(s)).\n"
                f"**Recommendation:** {drift.get('recommendation', '')}"
            )
        return reply(
            "### Population Stability Index (PSI)\n"
            "PSI measures how strongly live input feature distributions have shifted compared to the model's training reference:\n"
            "- **PSI < 0.10:** Low / negligible drift (distribution stable)\n"
            "- **0.10 ≤ PSI < 0.25:** Moderate drift (monitor closely)\n"
            "- **PSI ≥ 0.25:** High / significant drift (inspect data quality & consider recalibration)\n"
            "Note: High PSI indicates **input shift**, not proven accuracy drop without labelled failure outcomes."
            + psi_text,
            intent="psi_explanation",
        )

    if _has_any(ql, ("limitation", "drawback", "weakness", "constraint", "missing sensor", "why no temperature", "temperature available")):
        return reply(_format_dataset_limitations(dataset_info), intent="dataset_limitations")

    if _has_any(ql, ("rul model", "explain rul", "how is rul", "remaining life model", "regression model", "lobo")):
        return reply(_format_rul_model(eval_results), intent="rul_model")

    if _has_any(ql, ("model performance", "explain model", "model metric", "model accuracy", "compare model", "best model", "evaluation metric", "pr-auc", "roc-auc", "f1 score", "f1-score")):
        return reply(_format_model_performance(eval_results), intent="model_performance")

    if _has_any(ql, ("explain failure prediction", "how does failure prediction", "how does prediction work", "classification model", "classifier", "loeo")):
        return reply(_format_failure_prediction_explanation(eval_results), intent="failure_prediction")

    # --- Guard: No active dataset ---
    if not machines:
        return reply(
            "No active dataset is loaded right now. Open **Data & Model Studio** to upload a validated CSV or activate the **NASA IMS Bearing Dataset** so I can analyze machine health, failure risk, and RUL.",
            intent="no_dataset",
        )

    mentioned = _find_mentioned_machines(qu, machines)
    unknown_ids = _find_unknown_machine_ids(qu, machines)

    # --- Guard: Unknown machine ID explicitly requested ---
    if unknown_ids and not mentioned:
        sample_ids = ", ".join(m["machine_id"] for m in machines[:12])
        return reply(
            f"### Asset Not Found\n"
            f"The machine ID(s) **{', '.join(unknown_ids)}** are not present in the active dataset.\n"
            f"- **Available asset IDs ({len(machines)}):** {sample_ids}\n"
            f"Please rephrase using one of the active machine IDs above.",
            intent="unknown_machine",
        )

    # --- 1. Compare machines (explicit 2+ IDs OR dynamic "two highest-risk / top two") ---
    is_compare = _has_any(ql, ("compare", " versus ", " vs ", " vs.", "side by side", "side-by-side", "which is riskier", "between "))
    if is_compare:
        focus = "rul" if _has_any(ql, ("rul", "remaining", "lower life")) else ("health" if _has_any(ql, ("health index", "healthier", "better health")) else None)
        if len(mentioned) >= 2:
            a, b = mentioned[0], mentioned[1]
            return reply(_format_machine_comparison(a, b, rank_map, focus=focus), [a["machine_id"], b["machine_id"]], intent="compare_machines")
        if _has_any(ql, ("highest", "top two", "top 2", "two riskiest", "two most", "critical", "worst", "two highest")):
            if len(rankings) >= 2:
                m_map = {m["machine_id"]: m for m in machines}
                a = m_map.get(rankings[0]["machine_id"])
                b = m_map.get(rankings[1]["machine_id"])
                if a and b:
                    return reply(_format_machine_comparison(a, b, rank_map, focus=focus), [a["machine_id"], b["machine_id"]], intent="compare_top_two")
        if len(mentioned) == 1:
            # Compare mentioned machine against #1 highest-risk other machine
            m_map = {m["machine_id"]: m for m in machines}
            other_rank = next((r for r in rankings if r["machine_id"] != mentioned[0]["machine_id"]), None)
            if other_rank and other_rank["machine_id"] in m_map:
                b = m_map[other_rank["machine_id"]]
                return reply(_format_machine_comparison(mentioned[0], b, rank_map, focus=focus), [mentioned[0]["machine_id"], b["machine_id"]], intent="compare_machines")

    # --- 2. Specific single machine query (dynamic ID match) ---
    if len(mentioned) == 1:
        m = mentioned[0]
        r = rank_map.get(m["machine_id"], {})
        return reply(_format_machine_detail(m, r, ql), [m["machine_id"]], intent="machine_detail")

    # --- 3. Model drift ---
    if _has_any(ql, ("drift", "distribution shift", "shifted feature", "data shift")):
        if drift and drift.get("available"):
            top_feats = sorted(
                [f for f in (drift.get("features") or []) if f.get("psi") is not None],
                key=lambda x: -x["psi"],
            )[:3]
            feat_note = "\n".join(f"- **{f['label']}:** PSI `{f['psi']}`" for f in top_feats)
            return reply(
                f"### Model Drift Check\n"
                f"- **Severity:** **{drift['severity']}** (Overall PSI = **{drift['overall_psi']}**)\n"
                f"- **Shifted Features:** **{drift['drifted_features_count']}** vs training reference\n"
                + (f"{feat_note}\n" if feat_note else "")
                + f"- **Recommendation:** {drift['recommendation']}\n"
                f"- Note: PSI detects input distribution shift — it does not prove accuracy dropped without ground-truth failure labels.",
                intent="model_drift",
            )
        return reply("Drift monitoring data is currently unavailable for the active dataset.", intent="model_drift")

    # --- 4. Active dataset overview ---
    if _has_any(ql, ("active dataset", "describe dataset", "describe the dataset", "about the dataset", "what dataset", "dataset info", "how many snapshots", "how many rows", "nasa ims")):
        return reply(_format_dataset_info(dataset_meta, dataset_info, machines), intent="active_dataset")

    # --- 5. Maintenance cost summary ---
    if _has_any(ql, ("cost", "saving", "budget", "expense", "preventive", "corrective", "financial", "usd", "spend")):
        if cost and cost.get("settings"):
            cur = cost["settings"]["currency"]
            actual_logged = sum(float(mr.get("cost") or 0.0) for mr in (maintenance_records or []))
            return reply(
                f"### Maintenance Cost Summary ({cur})\n"
                f"- **Estimated Preventive Total:** **{cost['preventive']['total_cost']:,.2f} {cur}**\n"
                f"- **Expected Corrective Total:** **{cost['corrective']['total_cost']:,.2f} {cur}**\n"
                f"- **Illustrative Net Delta (Potential Savings):** **{cost['potential_savings_est']:,.2f} {cur}**\n"
                f"- **Logged Actual Maintenance Spend:** **{actual_logged:,.2f} {cur}** ({len(maintenance_records or [])} record(s))\n"
                f"- Note: Preventive/corrective figures use user-configurable assumptions and are estimates, not guaranteed savings.",
                intent="cost_summary",
            )
        return reply("Cost analysis settings are not available right now.", intent="cost_summary")

    # --- 6. Status counts & status filtering (BEFORE generic priority checks!) ---
    if _has_any(ql, ("how many", "count", "which machine", "which bearing", "list ", "show ")):
        if _has_any(ql, ("warning status", "are warning", "in warning", "at warning", "warning machine", "warning bearing")):
            warn_m = [m for m in machines if m.get("status") == "Warning"]
            if not warn_m:
                return reply("There are currently **0 machines** in **Warning** status.", intent="status_filter_warning")
            lines = [f"### Warning Status Assets ({len(warn_m)} of {len(machines)})"]
            for m in warn_m:
                lines.append(f"- **{m['machine_id']}** ({m.get('machine_label', m['machine_id'])}): Prob **{_fmt(m.get('failure_prob_pct'), '%')}** | RUL **{_fmt(m.get('rul_hours'), ' h')}** | HI **{_fmt(m.get('health_index'), '/100')}**")
            return reply("\n".join(lines), [m["machine_id"] for m in warn_m], intent="status_filter_warning")

        if _has_any(ql, ("healthy", "normal status", "good condition")):
            ok_m = [m for m in machines if m.get("status") == "Healthy"]
            lines = [f"### Healthy Assets ({len(ok_m)} of {len(machines)})"]
            if ok_m:
                for m in ok_m:
                    lines.append(f"- **{m['machine_id']}**: HI **{_fmt(m.get('health_index'), '/100')}** | Prob **{_fmt(m.get('failure_prob_pct'), '%')}** | RUL **{_fmt(m.get('rul_hours'), ' h')}**")
            return reply("\n".join(lines), [m["machine_id"] for m in ok_m[:6]], intent="status_filter_healthy")

        if _has_any(ql, ("how many", "count", "list ", "which machines are")) and "critical" in ql and not _has_any(ql, ("most critical", "explain the most critical", "top ")):
            crit_m = [m for m in machines if m.get("status") == "Critical"]
            lines = [f"### Critical Assets ({len(crit_m)} of {len(machines)})"]
            for m in crit_m:
                r = rank_map.get(m["machine_id"], {})
                lines.append(f"- **{m['machine_id']}**: Risk Score **{_fmt(r.get('risk_score'), '/100')}** | Prob **{_fmt(m.get('failure_prob_pct'), '%')}** | RUL **{_fmt(m.get('rul_hours'), ' h')}**")
            if not crit_m:
                lines.append("- No machines are currently in **Critical** status.")
            return reply("\n".join(lines), [m["machine_id"] for m in crit_m[:6]], intent="status_filter_critical")

    # --- 7. Specific Fleet Rankings (checked carefully to avoid collisions) ---
    # 7a. Lowest RUL (must NOT trigger on generic "probability")
    if _has_any(ql, ("lowest rul", "least rul", "remaining useful life", "shortest life", "shortest rul", "closest to end of life", "lowest remaining", "least remaining", "end of life", "eol", "rul")):
        low = sorted([m for m in machines if m.get("rul_hours") is not None], key=lambda x: x["rul_hours"])[:4]
        if not low:
            return reply("RUL estimates are not available for the active dataset.", intent="lowest_rul")
        lines = [
            f"### Lowest Estimated Remaining Useful Life",
            f"**{low[0]['machine_label']} (`{low[0]['machine_id']}`)** has the lowest estimated RUL at **{_fmt(low[0]['rul_hours'], ' operating hours')}** (80% CI: {_fmt(low[0].get('rul_low'))}–{_fmt(low[0].get('rul_high'))} h).",
        ]
        for m in low:
            lines.append(f"- **{m['machine_id']}** ({m.get('status')}): **{_fmt(m.get('rul_hours'), ' h')}** left | Prob {_fmt(m.get('failure_prob_pct'), '%')} | HI {_fmt(m.get('health_index'), '/100')}")
        lines.append("Note: RUL comes from a separate regression model capped at 120 operating hours.")
        return reply("\n".join(lines), [m["machine_id"] for m in low], intent="lowest_rul")

    # 7b. Highest Failure Probability
    if _has_any(ql, ("failure probability", "highest probability", "highest failure", "most likely to fail", "likely to fail", "fail soon", "probability")):
        top = sorted([m for m in machines if m.get("failure_prob_pct") is not None], key=lambda x: -x["failure_prob_pct"])[:4]
        if not top:
            return reply("Failure probability predictions are not available for the active dataset.", intent="highest_failure_prob")
        lines = [
            f"### Highest Predicted Failure Probability",
            f"**{top[0]['machine_label']} (`{top[0]['machine_id']}`)** has the highest predicted failure probability at **{_fmt(top[0]['failure_prob_pct'], '%')}** (next {top[0].get('horizon_hours', 24):.0f} operating hours).",
        ]
        for m in top:
            lines.append(f"- **{m['machine_id']}** ({m.get('status')}): **{_fmt(m.get('failure_prob_pct'), '%')}** | RUL {_fmt(m.get('rul_hours'), ' h')} | HI {_fmt(m.get('health_index'), '/100')}")
        return reply("\n".join(lines), [m["machine_id"] for m in top], intent="highest_failure_prob")

    # 7c. Explain the most critical machine (no explicit ID)
    if _has_any(ql, ("explain the most critical", "why is the most critical", "explain critical", "about the most critical", "details of the most critical")):
        if rankings:
            top_id = rankings[0]["machine_id"]
            top_m = next((m for m in machines if m["machine_id"] == top_id), None)
            if top_m:
                return reply(_format_machine_detail(top_m, rankings[0], ql), [top_id], intent="explain_most_critical")

    # 7d. Highest inspection priority / top 3 high-risk
    if _has_any(ql, ("inspect first", "inspection first", "require inspection", "requires inspection", "needs attention", "need attention", "focus maintenance", "highest priority", "priority machine", "most critical", "highest risk", "high-risk", "high risk", "top three", "top 3", "worst", "urgent", "inspect next")):
        if not rankings:
            return reply("Risk ranking is currently unavailable.", intent="inspection_priority")
        top3 = rankings[:3]
        lines = [
            f"### Top Maintenance Inspection Priority",
            f"Inspect **{top3[0]['machine_label']} (`{top3[0]['machine_id']}`)** first (Rank **#1**, Risk Score **{_fmt(top3[0]['risk_score'], '/100')}**).",
            "Top 3 priority assets by normalized risk score (35% Prob + 25% RUL Urgency + 20% HI Loss + 10% Anomalies + 10% Alerts):",
        ]
        for t in top3:
            lines.append(
                f"- **#{t['rank']} {t['machine_id']}** ({t['risk_category']}): Score **{_fmt(t['risk_score'], '/100')}** | "
                f"Prob {_fmt(t.get('failure_prob_pct'), '%')} | RUL {_fmt(t.get('rul_hours'), ' h')} | Driver: {t.get('main_contributor', 'N/A')}"
            )
        lines.append(f"**Recommended Action:** {top3[0].get('recommended_action', '')}")
        return reply("\n".join(lines), [x["machine_id"] for x in top3], intent="inspection_priority")

    # --- 8. Maintenance activities & inspections ---
    if _has_any(ql, ("recently completed", "completed maintenance", "maintenance activities", "maintenance history", "maintenance log", "recent repair", "bearing replacement", "lubrication")):
        recs = list(maintenance_records or [])[:6]
        done_insp = [i for i in inspections if i.get("status") == "Completed"][:5]
        lines = ["### Completed Maintenance Activities"]
        if recs:
            lines.append(f"Latest logged maintenance records (**{len(maintenance_records or [])}** total):")
            for mr in recs:
                lines.append(
                    f"- **{mr.get('machine_id')}** — {mr.get('action_type')} by {mr.get('performed_by', 'Technician')} "
                    f"(`{mr.get('performed_at', '')}`, cost {_fmt(mr.get('cost'), '', 2)})"
                )
        else:
            lines.append("- No maintenance repair records have been logged yet in Maintenance Operations.")
        if done_insp:
            lines.append(f"Completed inspections (**{len(done_insp)}** shown):")
            for i in done_insp:
                lines.append(f"- **{i['machine_id']}** — {i.get('priority')} priority, Tech: {i.get('technician', 'Unassigned')}")
        refs = [mr.get("machine_id") for mr in recs if mr.get("machine_id")] + [i.get("machine_id") for i in done_insp if i.get("machine_id")]
        return reply("\n".join(lines), refs[:6], intent="maintenance_completed")

    if _has_any(ql, ("scheduled", "upcoming inspection")):
        sched = [i for i in inspections if i.get("status") in ("Scheduled", "In Progress")]
        pend = [i for i in inspections if i.get("status") == "Pending"]
        if not sched:
            return reply(
                f"### Scheduled Inspections\nThere are currently **0 scheduled / in-progress inspections** (**{len(pend)}** pending awaiting scheduling).",
                intent="inspections_scheduled",
            )
        lines = [f"### Scheduled & In-Progress Inspections ({len(sched)} total, {len(pend)} pending)"]
        for i in sched[:6]:
            lines.append(f"- **{i['machine_id']}** ({i['status']}) — Priority **{i['priority']}**, Date: `{i.get('scheduled_date') or i.get('suggested_date') or '—'}`, Tech: {i.get('technician', 'Unassigned')}")
        return reply("\n".join(lines), [i["machine_id"] for i in sched[:6]], intent="inspections_scheduled")

    if _has_any(ql, ("pending", "inspection", "maintenance task", "priority task", "technician", "overdue")):
        pend = [i for i in inspections if i.get("status") == "Pending"]
        sched = [i for i in inspections if i.get("status") == "Scheduled"]
        overdue = [i for i in inspections if i.get("status") == "Overdue"]
        done = [i for i in inspections if i.get("status") == "Completed"]
        lines = [f"### Inspection Planner Status\n- Pending: **{len(pend)}** | Scheduled: **{len(sched)}** | Overdue: **{len(overdue)}** | Completed: **{len(done)}**"]
        shown = (overdue + pend)[:6]
        if shown:
            lines.append("**Top Open Tasks:**")
            for i in shown:
                lines.append(f"- **{i['machine_id']}** ({i['status']}) — Priority **{i['priority']}**, Target: `{i.get('scheduled_date') or i.get('suggested_date') or '—'}`, Tech: {i.get('technician', 'Unassigned')}")
        else:
            lines.append("- No pending or overdue inspections right now.")
        return reply("\n".join(lines), [i["machine_id"] for i in shown], intent="inspections_pending")

    # --- 9. Alerts summary ---
    if _has_any(ql, ("alert", "alarm", "notification")):
        open_a = [a for a in alerts if not a.get("acknowledged")]
        if "critical" in ql:
            focus_a = [a for a in open_a if a.get("severity") == "Critical"]
            title = f"Critical Open Alerts ({len(focus_a)} of {len(open_a)} unacknowledged)"
        elif "warning" in ql:
            focus_a = [a for a in open_a if a.get("severity") == "Warning"]
            title = f"Warning Open Alerts ({len(focus_a)} of {len(open_a)} unacknowledged)"
        else:
            focus_a = open_a
            crit_cnt = sum(1 for a in open_a if a.get("severity") == "Critical")
            warn_cnt = sum(1 for a in open_a if a.get("severity") == "Warning")
            title = f"Open Alerts Summary ({len(open_a)} unacknowledged: {crit_cnt} Critical, {warn_cnt} Warning)"
        lines = [f"### {title}"]
        if focus_a:
            for a in focus_a[:6]:
                lines.append(f"- **{a['severity']} | {a['machine_id']}** ({a['alert_type'].replace('_', ' ')}): {a['message']}")
        else:
            lines.append("- No matching unacknowledged alerts.")
        return reply("\n".join(lines), [a["machine_id"] for a in focus_a[:6] if a.get("machine_id") != "FLEET"], intent="alerts_summary")

    # --- 10. Fleet health overview (default well-structured answer) ---
    crit_ids = [m["machine_id"] for m in machines if m.get("status") == "Critical"]
    warn_ids = [m["machine_id"] for m in machines if m.get("status") == "Warning"]
    ok_ids = [m["machine_id"] for m in machines if m.get("status") == "Healthy"]
    his = [_safe_num(m.get("health_index")) for m in machines if _safe_num(m.get("health_index")) is not None]
    avg_hi = sum(his) / len(his) if his else None
    top_id = rankings[0]["machine_id"] if rankings else (crit_ids[0] if crit_ids else machines[0]["machine_id"])
    alt_id = rankings[1]["machine_id"] if len(rankings) > 1 else (machines[1]["machine_id"] if len(machines) > 1 else top_id)

    sample_hint = (
        f"*'Compare {top_id} and {alt_id}'*" if alt_id != top_id else f"*'Explain {top_id}'*"
    )
    return reply(
        f"### Fleet Health Overview ({len(machines)} Monitored Assets)\n"
        f"- **Critical:** **{len(crit_ids)}** ({', '.join(crit_ids) if crit_ids else 'None'})\n"
        f"- **Warning:** **{len(warn_ids)}** ({', '.join(warn_ids) if warn_ids else 'None'})\n"
        f"- **Healthy:** **{len(ok_ids)}** ({', '.join(ok_ids[:6])}{'…' if len(ok_ids) > 6 else ''})\n"
        f"- **Average Health Index:** **{_fmt(avg_hi, '/100')}**\n"
        f"- **Highest Priority Asset:** **{top_id}**"
        + (f" (Risk Score **{_fmt(rankings[0].get('risk_score'), '/100')}**)" if rankings else "")
        + f"\nTry asking: *'Which machine requires inspection first?'*, *'Explain {top_id}'*, "
        f"*'Which bearing has the lowest RUL?'*, {sample_hint}, *'Explain model performance'*, or *'Summarize current alerts'*.",
        crit_ids[:5] or [top_id],
        intent="fleet_overview",
    )


def build_suggested_questions(machines, rankings=None):
    """Build dynamic suggested questions using active dataset machine IDs."""
    top1 = rankings[0]["machine_id"] if rankings else (machines[0]["machine_id"] if machines else None)
    top2 = rankings[1]["machine_id"] if (rankings and len(rankings) > 1) else (machines[1]["machine_id"] if len(machines) > 1 else None)
    suggestions = [
        ("Inspect first?", "Which machine requires inspection first?"),
        ("Lowest RUL?", "Which bearing has the lowest RUL?"),
        ("Highest prob?", "Which machine has the highest failure probability?"),
    ]
    if top1:
        suggestions.append((f"Explain {top1}", f"Explain machine {top1}"))
    if top1 and top2 and top1 != top2:
        suggestions.append((f"{top1} vs {top2}", f"Compare {top1} and {top2}"))
    else:
        suggestions.append(("Compare top 2", "Compare the two highest-risk machines"))
    suggestions.extend([
        ("Current alerts", "Summarize the current alerts"),
        ("Pending tasks", "Which inspections are pending?"),
        ("Model metrics", "Explain the model performance"),
        ("Cost summary", "Show the maintenance cost summary"),
        ("Fleet health", "Explain the overall fleet condition"),
    ])
    return [{"label": lbl, "question": q} for lbl, q in suggestions]


def answer_question(question, machines, rankings, inspections, alerts,
                    drift=None, cost=None, maintenance_records=None,
                    eval_results=None, dataset_meta=None, dataset_info=None):
    """Use optional OPENAI_API_KEY if configured; otherwise run zero-hallucination local data engine."""
    q_clean = str(question or "").strip()
    if not q_clean:
        raise ValueError("Please enter a question.")

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if api_key:
        try:
            ctx = _build_context_snapshot(
                machines, rankings, inspections, alerts,
                drift=drift, cost=cost,
                maintenance_records=maintenance_records,
                eval_results=eval_results,
                dataset_meta=dataset_meta,
            )
            model_name = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
            payload = {
                "model": model_name,
                "temperature": 0.1,
                "max_tokens": 500,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are an industrial predictive maintenance assistant. Answer clearly and concisely using ONLY "
                            "the LIVE DATA JSON provided. Cite exact machine IDs and metrics. Never fabricate readings, "
                            "predictions, credentials, or unavailable sensors like temperature."
                        ),
                    },
                    {"role": "user", "content": f"LIVE DATA:\n{json.dumps(ctx)}\n\nQUESTION: {q_clean}"},
                ],
            }
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                choices = data.get("choices") or []
                msg = (choices[0].get("message") or {}) if choices else {}
                ans = str(msg.get("content") or "").strip()
                if not ans:
                    raise ValueError("Empty response from external AI provider.")
                return {
                    "answer": ans,
                    "machines_referenced": [m["machine_id"] for m in _find_mentioned_machines(q_clean.upper(), machines)],
                    "mode": "external_llm",
                    "mode_label": f"OpenAI ({model_name})",
                    "intent": "external_llm",
                }
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, KeyError, IndexError, json.JSONDecodeError) as exc:
            logger.warning("External AI request failed (%s); falling back to local data engine.", type(exc).__name__)
            res = _deterministic_answer(
                q_clean, machines, rankings, inspections, alerts,
                drift=drift, cost=cost, maintenance_records=maintenance_records,
                eval_results=eval_results, dataset_meta=dataset_meta, dataset_info=dataset_info,
            )
            res["mode"] = "local_data_engine_fallback"
            res["mode_label"] = "Local Data Engine (API Fallback)"
            res["fallback_notice"] = "External AI request was unavailable; answered using the local live-data engine."
            return res
        except Exception as exc:
            logger.warning("Unexpected external AI error (%s); falling back to local data engine.", type(exc).__name__)
            res = _deterministic_answer(
                q_clean, machines, rankings, inspections, alerts,
                drift=drift, cost=cost, maintenance_records=maintenance_records,
                eval_results=eval_results, dataset_meta=dataset_meta, dataset_info=dataset_info,
            )
            res["mode"] = "local_data_engine_fallback"
            res["mode_label"] = "Local Data Engine (API Fallback)"
            res["fallback_notice"] = "External AI request failed; answered using the local live-data engine."
            return res

    return _deterministic_answer(
        q_clean, machines, rankings, inspections, alerts,
        drift=drift, cost=cost, maintenance_records=maintenance_records,
        eval_results=eval_results, dataset_meta=dataset_meta, dataset_info=dataset_info,
    )
