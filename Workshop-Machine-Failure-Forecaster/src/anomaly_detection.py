"""Model C: Isolation Forest Anomaly Detection (unsupervised early-life model).

Learns the nominal vibration pattern from the early healthy prefix of each
training experiment (strictly avoiding near-endpoint degradation data) and
scores subsequent recordings by how strongly they deviate from normal operation.

IMPORTANT:
Anomaly scores are NOT calibrated failure probabilities. A high anomaly score
indicates unusual operating behaviour relative to the learned healthy baseline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.classification_model import select_compact_features


@dataclass
class VibrationAnomalyDetector:
    """Isolation Forest trained on early-life nominal vibration snapshots."""

    feature_columns: List[str] = field(default_factory=list)
    n_estimators: int = 200
    contamination: float = 0.05
    healthy_prefix_fraction: float = 0.25
    random_state: int = 42
    pipeline_: Optional[Pipeline] = None
    score_min_: float = 0.0
    score_max_: float = 1.0
    threshold_raw_: float = 0.0
    threshold_norm_: float = 0.50
    is_fitted_: bool = False

    def fit(self, df: pd.DataFrame) -> "VibrationAnomalyDetector":
        """Fit Isolation Forest on early-life healthy prefix of training experiments."""
        if df is None or df.empty:
            raise ValueError("Cannot fit IsolationForest on an empty DataFrame.")

        healthy_parts: List[pd.DataFrame] = []
        for _, grp in df.groupby("experiment_id", sort=False):
            g = grp.sort_values("timestamp")
            n_prefix = max(int(len(g) * self.healthy_prefix_fraction), min(30, len(g)))
            healthy_parts.append(g.iloc[:n_prefix])
        healthy_df = pd.concat(healthy_parts, ignore_index=True)

        if not self.feature_columns:
            ratio_cols = [c for c in healthy_df.columns if c.endswith("_ratio_to_early")]
            self.feature_columns = ratio_cols if len(ratio_cols) >= 3 else select_compact_features(healthy_df)

        missing = [c for c in self.feature_columns if c not in healthy_df.columns]
        if missing:
            raise ValueError(f"Missing feature columns for anomaly detector: {missing}")

        X_healthy = healthy_df[self.feature_columns].replace([np.inf, -np.inf], np.nan)
        self.pipeline_ = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
                (
                    "iso",
                    IsolationForest(
                        n_estimators=self.n_estimators,
                        contamination=self.contamination,
                        random_state=self.random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        self.pipeline_.fit(X_healthy)

        # Compute raw anomaly scores (-decision_function: higher => MORE anomalous)
        prep = self.pipeline_[:-1].transform(X_healthy)
        raw_healthy = -self.pipeline_.named_steps["iso"].decision_function(prep)

        # Normalize using healthy distribution percentiles + margin for severe degradation spikes
        self.score_min_ = float(np.quantile(raw_healthy, 0.05))
        self.score_max_ = float(np.quantile(raw_healthy, 0.995) + 0.18)
        if self.score_max_ <= self.score_min_:
            self.score_max_ = self.score_min_ + 1.0

        # Threshold set at the 99th percentile of healthy early-life scores to control false alarms
        self.threshold_raw_ = float(np.quantile(raw_healthy, 0.99))
        self.threshold_norm_ = float(
            np.clip((self.threshold_raw_ - self.score_min_) / (self.score_max_ - self.score_min_), 0.0, 1.0)
        )
        self.is_fitted_ = True
        return self

    def anomaly_score_raw(self, df: pd.DataFrame) -> np.ndarray:
        """Return raw anomaly score (higher = more abnormal; NOT a probability)."""
        if not self.is_fitted_ or self.pipeline_ is None:
            raise RuntimeError("Detector must be fitted before scoring.")
        if df.empty:
            return np.array([], dtype=np.float64)
        missing = [c for c in self.feature_columns if c not in df.columns]
        if missing:
            raise ValueError(f"Input missing required feature columns: {missing}")
        X = df[self.feature_columns].replace([np.inf, -np.inf], np.nan)
        prep = self.pipeline_[:-1].transform(X)
        return -self.pipeline_.named_steps["iso"].decision_function(prep)

    def anomaly_score_normalized(self, df: pd.DataFrame) -> np.ndarray:
        """Return normalized anomaly score in [0, 1] for visual comparison (NOT a failure probability)."""
        raw = self.anomaly_score_raw(df)
        return np.clip((raw - self.score_min_) / (self.score_max_ - self.score_min_), 0.0, 1.0)

    def predict(self, df: pd.DataFrame, threshold_norm: Optional[float] = None) -> np.ndarray:
        thr = self.threshold_norm_ if threshold_norm is None else float(threshold_norm)
        return (self.anomaly_score_normalized(df) >= thr).astype(int)

    def get_metadata(self) -> Dict[str, object]:
        return {
            "model_name": "IsolationForest",
            "model_type": "unsupervised_anomaly_detection",
            "n_estimators": self.n_estimators,
            "contamination": self.contamination,
            "healthy_prefix_fraction": self.healthy_prefix_fraction,
            "threshold_norm": round(self.threshold_norm_, 4),
            "threshold_raw": round(self.threshold_raw_, 4),
            "caveat": (
                "Anomaly scores measure deviation from early-life normal operation. "
                "They are NOT calibrated failure probabilities."
            ),
        }
