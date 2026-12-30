"""Scientifically rigorous ML training & evaluation pipeline for NASA IMS bearings.

Two SEPARATE models:
1. Failure Probability Classification (horizon = 24 operating hours before failure).
2. Remaining Useful Life (RUL) Regression (trained ONLY on confirmed run-to-failure bearings,
   predicting operating hours remaining, capped piecewise-linear at RUL_CAP_HOURS).

Leakage Prevention:
- Splits are strictly at the EXPERIMENT / BEARING level (never random row-level splits!).
  - Fixed Split:
      * Train:      Test 1 (4 bearings: T1_B3 inner race fail, T1_B4 roller fail, T1_B1/B2 survived)
      * Validation: Test 3 (4 bearings: T3_B3 outer race fail, T3_B1/B2/B4 survived) -> threshold tuning
      * Test:       Test 2 (4 bearings: T2_B1 outer race fail, T2_B2/B3/B4 survived) -> strictly unseen
  - Cross-Validation:
      * Leave-One-Experiment-Out (LOEO) 3-fold CV across Test 1, Test 2, Test 3 so every single
        bearing run (4 failed + 8 survived) is evaluated truly out-of-sample.
- All features are strictly causal (snapshot itself + past snapshots only).
"""
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.core import evaluate_cost, sustained
from config import (
    CLASSIFIER_PATH,
    EVAL_RESULTS_PATH,
    IMS_FEATURES_PATH,
    MISS_COST,
    PREDICTION_HORIZON_HOURS,
    RUL_CAP_HOURS,
    RUL_MODEL_PATH,
    SUSTAINED_CONSECUTIVE,
)

# Strictly causal, axis-agnostic sensor features (works uniformly across Test 1 dual-axis & Tests 2/3 single-axis!)
FEATURE_COLS = [
    "rms", "std", "variance", "peak", "peak_to_peak",
    "crest_factor", "shape_factor", "impulse_factor", "skewness", "kurtosis",
    "dominant_freq_hz", "spectral_centroid_hz", "spectral_energy",
    "band_low_energy", "band_mid_energy", "band_high_energy", "band_vhf_energy",
    "bpfo_amp", "bpfi_amp", "bsf_amp", "ftf_amp",
    "rms_baseline_ratio", "rms_zscore",
    "peak_to_peak_baseline_ratio", "peak_to_peak_zscore",
    "kurtosis_baseline_ratio", "kurtosis_zscore",
    "crest_factor_baseline_ratio", "crest_factor_zscore",
    "spectral_energy_baseline_ratio", "spectral_energy_zscore",
    "rms_roll6", "rms_roll18", "rms_roll36", "rms_roll18_std",
    "kurtosis_roll6", "p2p_roll6", "spectral_energy_roll6",
    "rms_roc_1h", "rms_roc_3h", "energy_roc_1h",
    "rms_ratio_smooth", "health_index",
]

# RUL uses relative/degradation features so bearings with different baseline magnitudes generalize cleanly
RUL_FEATURE_COLS = [
    "rms_baseline_ratio", "rms_zscore", "rms_ratio_smooth",
    "peak_to_peak_baseline_ratio", "peak_to_peak_zscore",
    "kurtosis", "kurtosis_roll6", "kurtosis_zscore",
    "crest_factor", "crest_factor_baseline_ratio",
    "shape_factor", "impulse_factor", "skewness",
    "spectral_centroid_hz",
    "spectral_energy_baseline_ratio", "spectral_energy_zscore",
    "rms_roc_1h", "rms_roc_3h", "energy_roc_1h",
    "health_index",
    "bpfo_amp", "bpfi_amp", "bsf_amp", "ftf_amp",
]


def _safe_float(v, default=0.0):
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return default
    return float(v)


def _downsample_curve(x, y, max_pts=60):
    if len(x) <= max_pts:
        return [{"x": round(float(a), 4), "y": round(float(b), 4)} for a, b in zip(x, y)]
    idx = np.linspace(0, len(x) - 1, max_pts, dtype=int)
    return [{"x": round(float(x[i]), 4), "y": round(float(y[i]), 4)} for i in idx]


def _build_classifiers():
    return {
        "Logistic Regression": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=120, max_depth=8, min_samples_leaf=8,
                class_weight="balanced_subsample", n_jobs=1, random_state=42,
            )),
        ]),
        "Gradient Boosting": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(
                max_iter=140, max_depth=4, learning_rate=0.06,
                min_samples_leaf=16, class_weight="balanced", random_state=42,
            )),
        ]),
        "Extra Trees": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", ExtraTreesClassifier(
                n_estimators=120, max_depth=8, min_samples_leaf=8,
                class_weight="balanced_subsample", n_jobs=1, random_state=42,
            )),
        ]),
    }


def _build_regressors():
    return {
        "Ridge Regression": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("reg", Ridge(alpha=10.0)),
        ]),
        "Random Forest": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("reg", RandomForestRegressor(
                n_estimators=120, max_depth=8, min_samples_leaf=6,
                n_jobs=1, random_state=42,
            )),
        ]),
        "Gradient Boosting": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("reg", HistGradientBoostingRegressor(
                max_iter=140, max_depth=4, learning_rate=0.06,
                min_samples_leaf=12, random_state=42,
            )),
        ]),
        "Extra Trees": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("reg", ExtraTreesRegressor(
                n_estimators=120, max_depth=8, min_samples_leaf=6,
                n_jobs=1, random_state=42,
            )),
        ]),
    }


def _classification_metrics(y_true, y_prob, df_meta, thr=0.5, include_curves=False):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= thr).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    has_both = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both else None
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both else None

    # Sustained alert evaluation & warning lead time
    alert_flags = sustained(df_meta, y_pred, n=SUSTAINED_CONSECUTIVE, group_col="machine_id").astype(int).to_numpy()
    cost_info = evaluate_cost(y_true, alert_flags, df_meta["machine_id"], df_meta["timestamp"], MISS_COST)

    lead_times = []
    for mid, g in df_meta.assign(_a=alert_flags, _y=y_true).groupby("machine_id"):
        if g["_y"].sum() == 0:
            continue
        fail_op = float(g["operating_hours"].iloc[-1])
        first_alert = g[g["_a"] == 1]
        if not first_alert.empty:
            lead = max(0.0, fail_op - float(first_alert["operating_hours"].iloc[0]))
            lead_times.append({"machine_id": mid, "lead_time_hours": round(lead, 2)})

    out = {
        "threshold": round(float(thr), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "false_alarms": fp,
        "false_alarm_rate": round(fp / max(fp + tn, 1), 4),
        "support_pos": int(y_true.sum()),
        "support_neg": int((y_true == 0).sum()),
        "sustained_cost": cost_info,
        "lead_times": lead_times,
        "avg_lead_time_hours": round(float(np.mean([x["lead_time_hours"] for x in lead_times])), 2) if lead_times else None,
    }
    if include_curves and has_both:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        out["roc_curve"] = _downsample_curve(fpr, tpr, 55)
        out["pr_curve"] = _downsample_curve(rec[::-1], prec[::-1], 55)
    return out


def _tune_threshold(y_val, p_val, df_val):
    best_thr, best_score = 0.45, -1.0
    for thr in np.linspace(0.20, 0.80, 25):
        y_pred = (p_val >= thr).astype(int)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        # Prefer balanced F1 with mild recall bonus for safety-critical maintenance
        rec = recall_score(y_val, y_pred, zero_division=0)
        score = 0.7 * f1 + 0.3 * rec
        if score > best_score:
            best_score = score
            best_thr = float(thr)
    return round(best_thr, 3)


def _extract_feature_importance(pipeline, feat_cols, X_sample=None, y_sample=None, is_reg=False):
    est = pipeline.steps[-1][1]
    if hasattr(est, "feature_importances_"):
        raw = est.feature_importances_
    elif hasattr(est, "coef_"):
        c = np.asarray(est.coef_)
        raw = np.abs(c.ravel())
    elif X_sample is not None and y_sample is not None:
        from sklearn.inspection import permutation_importance
        scoring = "neg_mean_absolute_error" if is_reg else "roc_auc"
        try:
            sub_idx = np.linspace(0, len(X_sample) - 1, min(len(X_sample), 1500), dtype=int)
            pi = permutation_importance(
                pipeline, X_sample.iloc[sub_idx], np.asarray(y_sample)[sub_idx],
                n_repeats=3, random_state=42, scoring=scoring, n_jobs=1,
            )
            raw = np.maximum(pi.importances_mean, 0.0)
        except Exception:
            return {}
    else:
        return {}
    s = float(np.sum(raw)) or 1.0
    pairs = sorted(zip(feat_cols, raw / s), key=lambda kv: kv[1], reverse=True)
    return {k: round(float(v), 4) for k, v in pairs[:15]}


def _regression_metrics(y_true, y_pred, df_meta=None):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if np.var(y_true) > 1e-9 else None

    per_bearing = []
    if df_meta is not None and "machine_id" in df_meta.columns:
        tmp = df_meta.assign(_yt=y_true, _yp=y_pred)
        for bid, g in tmp.groupby("machine_id"):
            per_bearing.append({
                "machine_id": bid,
                "samples": int(len(g)),
                "mae": round(float(mean_absolute_error(g["_yt"], g["_yp"])), 2),
                "rmse": round(float(np.sqrt(mean_squared_error(g["_yt"], g["_yp"]))), 2),
                "r2": round(float(r2_score(g["_yt"], g["_yp"])), 4) if np.var(g["_yt"]) > 1e-9 else None,
            })

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4) if r2 is not None else None,
        "samples": int(len(y_true)),
        "per_bearing": per_bearing,
    }


def train_and_evaluate(features_csv=IMS_FEATURES_PATH, horizon_hours=PREDICTION_HORIZON_HOURS, rul_cap=RUL_CAP_HOURS):
    """Train failure classification & RUL regression models on real NASA IMS features."""
    df = pd.read_csv(features_csv, parse_dates=["timestamp"])
    df = df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)

    # Verify required feature columns exist
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected IMS feature columns: {missing}")

    # Label 1: Failure within next `horizon_hours` operating hours (for confirmed failed bearings ONLY)
    df["label_failure"] = np.where(
        (df["failed_bearing"] == 1) & (df["true_rul_hours"].notna()) & (df["true_rul_hours"] <= horizon_hours),
        1,
        0,
    ).astype(int)

    # Label 2: Capped piecewise-linear RUL (operating hours) for failed bearings ONLY
    df["target_rul_capped"] = df["true_rul_hours"].clip(lower=0.0, upper=rul_cap)

    # ------------------------------------------------------------------
    # PART A: FAILURE CLASSIFICATION (Experiment-level Train / Val / Test)
    #   Train: Test 1 (T1_B3 inner race fail, T1_B4 roller fail, T1_B1/B2 survived)
    #   Val:   Test 3 (T3_B3 outer race fail, T3_B1/B2/B4 survived)
    #   Test:  Test 2 (T2_B1 outer race fail, T2_B2/B3/B4 survived)
    # ------------------------------------------------------------------
    tr_df = df[df["experiment"] == "Test1"].copy()
    va_df = df[df["experiment"] == "Test3"].copy()
    te_df = df[df["experiment"] == "Test2"].copy()

    clf_comparison = []
    clf_models_fitted = {}
    clf_thresholds = {}
    clf_curves = {}
    clf_importances = {}

    for name, model in _build_classifiers().items():
        print(f"[CLF] Fitting {name}...", flush=True)
        model.fit(tr_df[FEATURE_COLS], tr_df["label_failure"])
        p_tr = model.predict_proba(tr_df[FEATURE_COLS])[:, 1]
        p_va = model.predict_proba(va_df[FEATURE_COLS])[:, 1]
        p_te = model.predict_proba(te_df[FEATURE_COLS])[:, 1]

        thr = _tune_threshold(va_df["label_failure"], p_va, va_df)
        m_tr = _classification_metrics(tr_df["label_failure"], p_tr, tr_df, thr)
        m_va = _classification_metrics(va_df["label_failure"], p_va, va_df, thr)
        m_te = _classification_metrics(te_df["label_failure"], p_te, te_df, thr, include_curves=True)

        # Leave-One-Experiment-Out (LOEO) 3-fold CV across ALL 12 bearings
        loeo_y, loeo_p, loeo_meta = [], [], []
        for held_out in ("Test1", "Test2", "Test3"):
            print(f"  [LOEO] {name} fold holdout={held_out}...", flush=True)
            f_tr = df[df["experiment"] != held_out]
            f_te = df[df["experiment"] == held_out]
            fold_model = _build_classifiers()[name]
            fold_model.fit(f_tr[FEATURE_COLS], f_tr["label_failure"])
            fp = fold_model.predict_proba(f_te[FEATURE_COLS])[:, 1]
            loeo_y.append(f_te["label_failure"].to_numpy())
            loeo_p.append(fp)
            loeo_meta.append(f_te[["machine_id", "timestamp", "operating_hours"]])

        loeo_all_y = np.concatenate(loeo_y)
        loeo_all_p = np.concatenate(loeo_p)
        loeo_all_meta = pd.concat(loeo_meta, ignore_index=True)
        m_loeo = _classification_metrics(loeo_all_y, loeo_all_p, loeo_all_meta, thr=0.5, include_curves=True)

        clf_comparison.append({
            "model": name,
            "threshold": thr,
            "train": m_tr,
            "val": m_va,
            "test": m_te,
            "loeo_cv": {k: v for k, v in m_loeo.items() if k not in ("roc_curve", "pr_curve")},
        })
        clf_curves[name] = {
            "test_roc": m_te.get("roc_curve", []),
            "test_pr": m_te.get("pr_curve", []),
            "loeo_roc": m_loeo.get("roc_curve", []),
            "loeo_pr": m_loeo.get("pr_curve", []),
        }
        print(f"  [IMP] {name}...", flush=True)
        clf_importances[name] = _extract_feature_importance(model, FEATURE_COLS, tr_df[FEATURE_COLS], tr_df["label_failure"], is_reg=False)
        clf_models_fitted[name] = model
        clf_thresholds[name] = thr

    # Pick best classifier by LOEO PR-AUC (primary metric for imbalanced failure prediction), tie-break F1
    best_clf_entry = max(
        clf_comparison,
        key=lambda r: (_safe_float(r["loeo_cv"]["pr_auc"], 0.0), _safe_float(r["loeo_cv"]["f1"], 0.0)),
    )
    best_clf_name = best_clf_entry["model"]

    # Refit production classifier on ALL 3 experiments AFTER evaluating out-of-sample LOEO & Test2!
    # Also save an out-of-sample prediction table from LOEO so Dashboard/Replay reflects honest OOS scores!
    prod_clf = _build_classifiers()[best_clf_name]
    prod_clf.fit(df[FEATURE_COLS], df["label_failure"])

    # Build strict baseline statistics from healthy segments (first 50 readings per bearing)
    baseline_stats = {}
    for col in FEATURE_COLS:
        s = df.loc[df["snapshot_idx"] < 50, col].dropna()
        baseline_stats[col] = {"mean": float(s.mean()), "std": float(max(s.std(), 1e-6))}

    # ------------------------------------------------------------------
    # PART B: RUL REGRESSION (ONLY confirmed run-to-failure bearings!)
    #   Failed bearings: T1_B3 (inner race), T1_B4 (roller), T2_B1 (outer race), T3_B3 (outer race)
    #   Fixed Split:
    #     * Train: T1_B3, T1_B4 (Test 1)
    #     * Val:   T3_B3 (Test 3)
    #     * Test:  T2_B1 (Test 2)
    #   PLUS Leave-One-Bearing-Out (LOBO) 4-fold CV across all 4 failed bearings!
    # ------------------------------------------------------------------
    fail_df = df[df["failed_bearing"] == 1].copy()
    r_tr = fail_df[fail_df["experiment"] == "Test1"].copy()
    r_va = fail_df[fail_df["experiment"] == "Test3"].copy()
    r_te = fail_df[fail_df["experiment"] == "Test2"].copy()

    failed_ids = sorted(fail_df["machine_id"].unique().tolist())

    reg_comparison = []
    reg_scatter = {}
    reg_importances = {}

    for name, reg in _build_regressors().items():
        print(f"[REG] Fitting {name}...", flush=True)
        reg.fit(r_tr[RUL_FEATURE_COLS], r_tr["target_rul_capped"])
        p_tr = np.clip(reg.predict(r_tr[RUL_FEATURE_COLS]), 0.0, rul_cap)
        p_va = np.clip(reg.predict(r_va[RUL_FEATURE_COLS]), 0.0, rul_cap)
        p_te = np.clip(reg.predict(r_te[RUL_FEATURE_COLS]), 0.0, rul_cap)

        m_tr = _regression_metrics(r_tr["target_rul_capped"], p_tr, r_tr)
        m_va = _regression_metrics(r_va["target_rul_capped"], p_va, r_va)
        m_te = _regression_metrics(r_te["target_rul_capped"], p_te, r_te)

        # LOBO 4-fold CV across all 4 failed bearings
        lobo_yt, lobo_yp, lobo_meta = [], [], []
        for held_bid in failed_ids:
            f_tr = fail_df[fail_df["machine_id"] != held_bid]
            f_te = fail_df[fail_df["machine_id"] == held_bid]
            fold_reg = _build_regressors()[name]
            fold_reg.fit(f_tr[RUL_FEATURE_COLS], f_tr["target_rul_capped"])
            fp = np.clip(fold_reg.predict(f_te[RUL_FEATURE_COLS]), 0.0, rul_cap)
            lobo_yt.append(f_te["target_rul_capped"].to_numpy())
            lobo_yp.append(fp)
            lobo_meta.append(f_te[["machine_id", "operating_hours", "timestamp"]])

        all_yt = np.concatenate(lobo_yt)
        all_yp = np.concatenate(lobo_yp)
        all_meta = pd.concat(lobo_meta, ignore_index=True)
        m_lobo = _regression_metrics(all_yt, all_yp, all_meta)

        # Downsample scatter points for clean interactive plotting
        step = max(1, len(all_yt) // 220)
        reg_scatter[name] = [
            {
                "actual": round(float(all_yt[i]), 2),
                "predicted": round(float(all_yp[i]), 2),
                "machine_id": str(all_meta["machine_id"].iloc[i]),
            }
            for i in range(0, len(all_yt), step)
        ]

        reg_comparison.append({
            "model": name,
            "train": m_tr,
            "val": m_va,
            "test": m_te,
            "lobo_cv": m_lobo,
        })
        reg_importances[name] = _extract_feature_importance(reg, RUL_FEATURE_COLS, r_tr[RUL_FEATURE_COLS], r_tr["target_rul_capped"], is_reg=True)

    # Prefer best RUL model by LOBO CV MAE (lowest error across unseen bearings)
    best_reg_entry = min(reg_comparison, key=lambda r: _safe_float(r["lobo_cv"]["mae"], 9999.0))
    best_reg_name = best_reg_entry["model"]

    # Production RUL regressor (always keep Random Forest tree-std fallback for uncertainty if chosen, else companion RF)
    prod_reg = _build_regressors()[best_reg_name]
    prod_reg.fit(fail_df[RUL_FEATURE_COLS], fail_df["target_rul_capped"])

    # Fit an uncertainty estimator (Random Forest) on failed bearings for real prediction intervals
    uncertainty_rf = _build_regressors()["Random Forest"]
    uncertainty_rf.fit(fail_df[RUL_FEATURE_COLS], fail_df["target_rul_capped"])

    # Save LOEO out-of-sample predictions back for honest Replay/Dashboard visualization
    oof_probs = np.zeros(len(df), dtype=float)
    for held_out in ("Test1", "Test2", "Test3"):
        f_tr = df[df["experiment"] != held_out]
        mask_te = (df["experiment"] == held_out).to_numpy()
        fm = _build_classifiers()[best_clf_name]
        fm.fit(f_tr[FEATURE_COLS], f_tr["label_failure"])
        oof_probs[mask_te] = fm.predict_proba(df.loc[mask_te, FEATURE_COLS])[:, 1]

    # Out-of-sample RUL predictions (LOBO for failed bearings; production model inference for survivors clearly marked)
    oof_rul = np.zeros(len(df), dtype=float)
    oof_rul_std = np.zeros(len(df), dtype=float)
    for held_bid in failed_ids:
        f_tr = fail_df[fail_df["machine_id"] != held_bid]
        mask_te = (df["machine_id"] == held_bid).to_numpy()
        fr = _build_regressors()[best_reg_name]
        fr.fit(f_tr[RUL_FEATURE_COLS], f_tr["target_rul_capped"])
        oof_rul[mask_te] = np.clip(fr.predict(df.loc[mask_te, RUL_FEATURE_COLS]), 0.0, rul_cap)

        # Tree-based uncertainty on held-out bearing
        ur = _build_regressors()["Random Forest"]
        ur.fit(f_tr[RUL_FEATURE_COLS], f_tr["target_rul_capped"])
        X_imp = ur.named_steps["imp"].transform(df.loc[mask_te, RUL_FEATURE_COLS])
        tree_preds = np.array([t.predict(X_imp) for t in ur.named_steps["reg"].estimators_])
        oof_rul_std[mask_te] = np.std(tree_preds, axis=0)

    # For non-failed (right-censored) bearings, predict using full model fitted on all 4 failed bearings
    mask_surv = (df["failed_bearing"] == 0).to_numpy()
    if mask_surv.any():
        oof_rul[mask_surv] = np.clip(prod_reg.predict(df.loc[mask_surv, RUL_FEATURE_COLS]), 0.0, rul_cap)
        X_imp_s = uncertainty_rf.named_steps["imp"].transform(df.loc[mask_surv, RUL_FEATURE_COLS])
        tree_preds_s = np.array([t.predict(X_imp_s) for t in uncertainty_rf.named_steps["reg"].estimators_])
        oof_rul_std[mask_surv] = np.std(tree_preds_s, axis=0)

    # Attach honest OOS predictions to ims_features.csv so app loads fast & never leaks!
    df["oof_failure_prob"] = np.round(oof_probs, 4)
    df["oof_rul_hours"] = np.round(oof_rul, 2)
    df["oof_rul_low"] = np.round(np.clip(oof_rul - 1.28 * oof_rul_std, 0.0, rul_cap), 2)   # ~80% interval
    df["oof_rul_high"] = np.round(np.clip(oof_rul + 1.28 * oof_rul_std, 0.0, rul_cap), 2)
    df["oof_rul_std"] = np.round(oof_rul_std, 2)
    df.to_csv(features_csv, index=False, float_format="%.6g")

    # Persist trained models
    joblib.dump({
        "model": prod_clf,
        "model_name": best_clf_name,
        "feature_cols": FEATURE_COLS,
        "threshold": best_clf_entry["threshold"],
        "horizon_hours": horizon_hours,
        "baseline_stats": baseline_stats,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset": "NASA IMS Bearing Dataset (3 experiments, 12 bearing runs)",
    }, CLASSIFIER_PATH, compress=3)

    joblib.dump({
        "model": prod_reg,
        "uncertainty_rf": uncertainty_rf,
        "model_name": best_reg_name,
        "feature_cols": RUL_FEATURE_COLS,
        "rul_cap_hours": rul_cap,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset": "NASA IMS Bearing Dataset (4 confirmed run-to-failure bearings)",
    }, RUL_MODEL_PATH, compress=3)

    eval_payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset": {
            "name": "NASA IMS Bearing Run-to-Failure Dataset",
            "total_rows": int(len(df)),
            "total_bearings": int(df["machine_id"].nunique()),
            "failed_bearings": failed_ids,
            "survived_bearings": sorted(df.loc[df["failed_bearing"] == 0, "machine_id"].unique().tolist()),
            "horizon_hours": horizon_hours,
            "rul_cap_hours": rul_cap,
            "miss_cost_assumption": MISS_COST,
            "sustained_consecutive": SUSTAINED_CONSECUTIVE,
        },
        "split_methodology": {
            "classification": {
                "fixed_split": "Train: Test 1 (4 bearings, 2 failed) | Validation: Test 3 (4 bearings, 1 failed) | Test: Test 2 (4 bearings, 1 failed)",
                "cross_validation": "Leave-One-Experiment-Out (LOEO) 3-fold CV across all 3 experiments (zero bearing/time leakage)",
            },
            "rul_regression": {
                "fixed_split": "Train: T1_B3, T1_B4 | Validation: T3_B3 | Test: T2_B1 (confirmed failed bearings only)",
                "cross_validation": "Leave-One-Bearing-Out (LOBO) 4-fold CV across all 4 run-to-failure bearings",
            },
        },
        "classification": {
            "best_model": best_clf_name,
            "models": clf_comparison,
            "curves": clf_curves,
            "feature_importance": clf_importances,
        },
        "rul_regression": {
            "best_model": best_reg_name,
            "models": reg_comparison,
            "scatter": reg_scatter,
            "feature_importance": reg_importances,
        },
        "limitations": [
            "Only 4 independent run-to-failure bearings are available in NASA IMS; cross-bearing RUL generalization error reflects real physical variability between inner-race, roller, and outer-race defects.",
            "Classification test set (Test 2) contains 1 failed bearing (T2_B1) and 3 healthy bearings; LOEO CV metrics provide a broader view across all 4 failure events.",
            "Operating hours exclude multi-day rig shutdown gaps (>30 minutes between snapshots).",
            "RUL regression target is capped at 120 operating hours (piecewise-linear PHM convention) because bearings show flat vibration during early healthy operation.",
            "Right-censored (survived) bearings have no true failure endpoint, so RUL estimates on them are unverified extrapolations.",
        ],
    }
    EVAL_RESULTS_PATH.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
    return eval_payload
