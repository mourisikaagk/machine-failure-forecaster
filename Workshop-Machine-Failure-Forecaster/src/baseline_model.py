"""Model A: Transparent Usage-Age Baseline (reference benchmark only).

Uses ONLY valid elapsed-time information (calendar or active operating hours
since experiment start / last reset) to score age-based risk relative to the
training experiments' run-to-failure durations.

IMPORTANT:
This is a transparent reference benchmark, NOT a sensor-based condition
predictor. It cannot detect early abnormal vibration or unexpected failures
that occur earlier than typical run duration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class UsageAgeBaseline:
    """Elapsed-time percentile / logistic-ramp reference baseline.

    Fits an empirical failure-age distribution from training run durations and
    maps current elapsed hours into a bounded reference risk score [0, 1].
    """

    age_column: str = "elapsed_active_hours"
    threshold_fraction: float = 0.85
    decision_threshold: float = 0.50
    train_durations_: List[float] = field(default_factory=list)
    median_duration_: float = 0.0
    alert_age_hours_: float = 0.0
    is_fitted_: bool = False

    def fit(self, df: pd.DataFrame, target_col: Optional[str] = None) -> "UsageAgeBaseline":
        """Fit baseline solely from elapsed-time durations of training experiments."""
        if df is None or df.empty:
            raise ValueError("Cannot fit UsageAgeBaseline on an empty DataFrame.")
        if self.age_column not in df.columns:
            raise ValueError(f"Required age column missing: {self.age_column}")

        durations: List[float] = []
        for _, grp in df.groupby("experiment_id"):
            if "censoring_flag" in grp.columns and (grp["censoring_flag"] == 1).all():
                continue
            vals = pd.to_numeric(grp[self.age_column], errors="coerce").dropna()
            if not vals.empty:
                durations.append(float(vals.max()))

        if not durations:
            # Fallback if all rows are unlabeled / single-series test fixture
            vals = pd.to_numeric(df[self.age_column], errors="coerce").dropna()
            durations = [float(vals.max())] if not vals.empty else [1.0]

        self.train_durations_ = durations
        self.median_duration_ = float(np.median(durations))
        self.alert_age_hours_ = max(self.median_duration_ * self.threshold_fraction, 1e-6)

        # If target_col is available, set alert age conservatively to min positive onset
        if target_col and target_col in df.columns:
            pos_ages = pd.to_numeric(df.loc[df[target_col] == 1, self.age_column], errors="coerce").dropna()
            if not pos_ages.empty:
                # Use median positive onset fraction (still purely elapsed-time based)
                self.alert_age_hours_ = float(max(np.quantile(pos_ages, 0.25), 1e-6))

        self.is_fitted_ = True
        return self

    def predict_score(self, df: pd.DataFrame) -> np.ndarray:
        """Return a monotonic elapsed-age reference score in [0, 1] (NOT calibrated failure probability)."""
        if not self.is_fitted_:
            raise RuntimeError("UsageAgeBaseline must be fitted before calling predict_score.")
        if df.empty:
            return np.array([], dtype=np.float64)
        if self.age_column not in df.columns:
            raise ValueError(f"Required age column missing: {self.age_column}")

        ages = pd.to_numeric(df[self.age_column], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        # Smooth sigmoid centered at alert_age_hours_ with scale = 15% of median duration
        scale = max(self.median_duration_ * 0.15, 1.0)
        z = np.clip((ages - self.alert_age_hours_) / scale, -30.0, 30.0)
        scores = 1.0 / (1.0 + np.exp(-z))
        return scores

    def predict(self, df: pd.DataFrame, threshold: Optional[float] = None) -> np.ndarray:
        """Binary baseline alert: 1 if age-based score >= threshold."""
        thr = self.decision_threshold if threshold is None else float(threshold)
        return (self.predict_score(df) >= thr).astype(int)

    def get_metadata(self) -> Dict[str, object]:
        return {
            "model_name": "UsageAgeBaseline",
            "model_type": "elapsed_time_reference_baseline",
            "age_column": self.age_column,
            "train_durations_hours": [round(d, 3) for d in self.train_durations_],
            "median_duration_hours": round(self.median_duration_, 3),
            "alert_age_hours": round(self.alert_age_hours_, 3),
            "decision_threshold": self.decision_threshold,
            "caveat": (
                "Reference baseline using elapsed time only. Does not inspect vibration "
                "signals and should not be interpreted as a machine failure predictor."
            ),
        }
