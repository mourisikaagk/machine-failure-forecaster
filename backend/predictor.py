"""Prediction engine: loads trained classifier & RUL regressor, computes explanations & uncertainty."""
import json

import joblib
import numpy as np
import pandas as pd

from backend.core import classify_status, status_color, sustained
from config import (
    CLASSIFIER_PATH,
    EVAL_RESULTS_PATH,
    PREDICTION_HORIZON_HOURS,
    RUL_CAP_HOURS,
    RUL_MODEL_PATH,
    SUSTAINED_CONSECUTIVE,
    THRESHOLDS,
)

# Human-readable labels for explanation factors
FEATURE_LABELS = {
    "rms": "Vibration RMS",
    "rms_baseline_ratio": "RMS vs Baseline Ratio",
    "rms_ratio_smooth": "Smoothed RMS Degradation Ratio",
    "rms_zscore": "RMS Baseline Deviation (z)",
    "rms_roll6": "RMS 1h Rolling Mean",
    "rms_roll18": "RMS 3h Rolling Mean",
    "rms_roll36": "RMS 6h Rolling Mean",
    "rms_roll18_std": "RMS 3h Volatility",
    "rms_roc_1h": "RMS Rate of Change (1h)",
    "rms_roc_3h": "RMS Rate of Change (3h)",
    "peak": "Peak Amplitude",
    "peak_to_peak": "Peak-to-Peak Amplitude",
    "peak_to_peak_baseline_ratio": "Peak-to-Peak vs Baseline",
    "peak_to_peak_zscore": "Peak-to-Peak Deviation (z)",
    "p2p_roll6": "Peak-to-Peak 1h Mean",
    "kurtosis": "Kurtosis (Impulsiveness)",
    "kurtosis_roll6": "Kurtosis 1h Mean",
    "kurtosis_baseline_ratio": "Kurtosis vs Baseline",
    "kurtosis_zscore": "Kurtosis Deviation (z)",
    "crest_factor": "Crest Factor",
    "crest_factor_baseline_ratio": "Crest Factor vs Baseline",
    "crest_factor_zscore": "Crest Factor Deviation (z)",
    "shape_factor": "Shape Factor",
    "impulse_factor": "Impulse Factor",
    "skewness": "Skewness",
    "std": "Signal Std Dev",
    "variance": "Signal Variance",
    "spectral_energy": "Total Spectral Energy",
    "spectral_energy_roll6": "Spectral Energy 1h Mean",
    "spectral_energy_baseline_ratio": "Spectral Energy vs Baseline",
    "spectral_energy_zscore": "Spectral Energy Deviation (z)",
    "energy_roc_1h": "Energy Rate of Change (1h)",
    "spectral_centroid_hz": "Spectral Centroid (Hz)",
    "dominant_freq_hz": "Dominant Frequency (Hz)",
    "band_low_energy": "Low-Band Energy (0-500 Hz)",
    "band_mid_energy": "Mid-Band Energy (500-2500 Hz)",
    "band_high_energy": "High-Band Energy (2.5-6 kHz)",
    "band_vhf_energy": "VHF-Band Energy (6-10 kHz)",
    "bpfo_amp": "BPFO Envelope Amp (236.4 Hz)",
    "bpfi_amp": "BPFI Envelope Amp (296.9 Hz)",
    "bsf_amp": "BSF Envelope Amp (139.9 Hz)",
    "ftf_amp": "FTF Envelope Amp (14.8 Hz)",
    "health_index": "Composite Health Index",
}


class PredictionEngine:
    def __init__(self):
        self.clf_bundle = None
        self.rul_bundle = None
        self.eval_results = None
        self.load()

    def load(self):
        if CLASSIFIER_PATH.exists():
            try:
                self.clf_bundle = joblib.load(CLASSIFIER_PATH)
            except Exception as exc:
                self.clf_bundle = None
                print(f"[WARN] Could not load classifier {CLASSIFIER_PATH}: {exc}")
        if RUL_MODEL_PATH.exists():
            try:
                self.rul_bundle = joblib.load(RUL_MODEL_PATH)
            except Exception as exc:
                self.rul_bundle = None
                print(f"[WARN] Could not load RUL model {RUL_MODEL_PATH}: {exc}")
        if EVAL_RESULTS_PATH.exists():
            try:
                self.eval_results = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
            except Exception:
                self.eval_results = None

    @property
    def is_ready(self):
        return self.clf_bundle is not None and self.rul_bundle is not None

    @property
    def clf_name(self):
        return self.clf_bundle.get("model_name", "Unknown") if self.clf_bundle else "Not Trained"

    @property
    def rul_name(self):
        return self.rul_bundle.get("model_name", "Unknown") if self.rul_bundle else "Not Trained"

    @property
    def horizon_hours(self):
        return float(self.clf_bundle.get("horizon_hours", PREDICTION_HORIZON_HOURS)) if self.clf_bundle else PREDICTION_HORIZON_HOURS

    @property
    def rul_cap_hours(self):
        return float(self.rul_bundle.get("rul_cap_hours", RUL_CAP_HOURS)) if self.rul_bundle else RUL_CAP_HOURS

    def explain_row(self, row, top_k=4):
        """Return the top contributing sensor deviations relative to healthy baseline stats."""
        if not self.clf_bundle:
            return []
        stats = self.clf_bundle.get("baseline_stats", {})
        # Prefer global model importance weighting if available
        imp_map = {}
        if self.eval_results:
            imp_map = self.eval_results.get("classification", {}).get("feature_importance", {}).get(self.clf_name, {})

        candidates = []
        for col, st in stats.items():
            if col not in row or pd.isna(row[col]):
                continue
            val = float(row[col])
            mean = float(st["mean"])
            std = float(st["std"]) or 1e-6
            z = (val - mean) / std
            if abs(z) < 0.75:
                continue
            weight = float(imp_map.get(col, 0.02)) + 0.02
            score = abs(z) * weight
            direction = "above" if z > 0 else "below"
            # For health index, lower is worse
            if col == "health_index":
                impact = "increases risk" if z < 0 else "supports health"
            else:
                impact = "increases risk" if z > 0 else "within normal"
            candidates.append({
                "feature": col,
                "label": FEATURE_LABELS.get(col, col.replace("_", " ").title()),
                "value": round(val, 4),
                "baseline_mean": round(mean, 4),
                "z_score": round(max(min(z, 25.0), -25.0), 2),
                "direction": direction,
                "impact": impact,
                "_score": score,
            })

        candidates.sort(key=lambda x: x["_score"], reverse=True)
        out = []
        for c in candidates[:top_k]:
            c.pop("_score", None)
            out.append(c)
        return out

    def score_dataframe(self, df, use_oof_if_present=True):
        """Return copy of df enriched with failure_prob, rul_hours, interval bounds, sustained_alert, and status."""
        out = df.copy()

        # Classification
        if use_oof_if_present and "oof_failure_prob" in out.columns and out["oof_failure_prob"].notna().all():
            out["failure_prob"] = out["oof_failure_prob"].astype(float).clip(0.0, 1.0)
            out["prediction_source"] = "out_of_sample_loeo"
        elif self.clf_bundle is not None:
            cols = self.clf_bundle["feature_cols"]
            if all(c in out.columns for c in cols):
                probs = self.clf_bundle["model"].predict_proba(out[cols])[:, 1]
                out["failure_prob"] = np.clip(probs, 0.0, 1.0)
                out["prediction_source"] = "trained_model_inference"
            else:
                out["failure_prob"] = np.nan
                out["prediction_source"] = "unavailable_missing_features"
        else:
            out["failure_prob"] = np.nan
            out["prediction_source"] = "model_not_trained"

        # RUL Regression (separate model — NEVER reusing failure_prob!)
        if use_oof_if_present and "oof_rul_hours" in out.columns and out["oof_rul_hours"].notna().all():
            out["rul_hours"] = out["oof_rul_hours"].astype(float)
            out["rul_low"] = out["oof_rul_low"].astype(float) if "oof_rul_low" in out.columns else out["rul_hours"]
            out["rul_high"] = out["oof_rul_high"].astype(float) if "oof_rul_high" in out.columns else out["rul_hours"]
            out["rul_std"] = out["oof_rul_std"].astype(float) if "oof_rul_std" in out.columns else 0.0
            out["rul_source"] = "out_of_sample_lobo"
        elif self.rul_bundle is not None:
            cols = self.rul_bundle["feature_cols"]
            if all(c in out.columns for c in cols):
                cap = float(self.rul_bundle.get("rul_cap_hours", RUL_CAP_HOURS))
                pred = np.clip(self.rul_bundle["model"].predict(out[cols]), 0.0, cap)
                out["rul_hours"] = pred
                # Tree-spread uncertainty estimate via Random Forest ensemble
                urf = self.rul_bundle.get("uncertainty_rf")
                if urf is not None:
                    X_imp = urf.named_steps["imp"].transform(out[cols])
                    trees = np.array([t.predict(X_imp) for t in urf.named_steps["reg"].estimators_])
                    std = np.std(trees, axis=0)
                else:
                    std = np.zeros_like(pred)
                out["rul_std"] = std
                out["rul_low"] = np.clip(pred - 1.28 * std, 0.0, cap)
                out["rul_high"] = np.clip(pred + 1.28 * std, 0.0, cap)
                out["rul_source"] = "trained_model_inference"
            else:
                out["rul_hours"] = np.nan
                out["rul_low"] = np.nan
                out["rul_high"] = np.nan
                out["rul_std"] = np.nan
                out["rul_source"] = "unavailable_missing_features"
        else:
            out["rul_hours"] = np.nan
            out["rul_low"] = np.nan
            out["rul_high"] = np.nan
            out["rul_std"] = np.nan
            out["rul_source"] = "model_not_trained"

        # Sustained failure warning (3 consecutive readings above warning threshold)
        flag = (out["failure_prob"].fillna(0.0) >= THRESHOLDS["prob_warning"])
        out["sustained_alert"] = sustained(out, flag, n=SUSTAINED_CONSECUTIVE, group_col="machine_id").astype(int)

        # Status classification
        hi_series = out["health_index"] if "health_index" in out.columns else pd.Series(np.nan, index=out.index)
        out["status"] = [
            classify_status(p, r, h, THRESHOLDS)
            for p, r, h in zip(out["failure_prob"], out["rul_hours"], hi_series)
        ]
        out["status_color"] = [status_color(s) for s in out["status"]]
        return out
