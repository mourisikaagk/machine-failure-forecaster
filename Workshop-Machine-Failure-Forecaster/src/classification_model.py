"""Model B: Random Forest Classifier for near-term failure risk estimation.

Trains strictly on genuine sensor-derived features (excluding raw timestamps,
filenames, experiment IDs, countdown labels, and post-failure measurements).
Supports class-imbalance handling, median imputation, feature importance,
permutation importance, and reproducible hyperparameter configuration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline

from src.config_utils import setup_logger

logger = setup_logger(__name__)

# Columns that MUST NEVER be used as ML features (IDs, timestamps, targets, or future-derived)
NON_FEATURE_COLUMNS = {
    "experiment_id",
    "filename",
    "filepath",
    "timestamp",
    "endpoint_timestamp",
    "peak_rms_channel",
    "label_source",
    "censoring_flag",
    "is_post_failure",
    "time_to_endpoint_hours",
    "rul_fraction",
    "elapsed_calendar_hours",
    "elapsed_active_hours",
    "hours_since_reset",
    "recording_index",
    "lifecycle_segment",
    "is_gap_after_downtime",
    "n_channels",
    "delta_minutes",
}


def select_sensor_feature_columns(df: pd.DataFrame) -> List[str]:
    """Select strictly numeric, sensor-derived features with zero target/time leakage."""
    cols: List[str] = []
    for col in df.columns:
        if col in NON_FEATURE_COLUMNS:
            continue
        if col.startswith("label_") or col.startswith("time_to_"):
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        # Exclude constant or all-NaN columns
        series = pd.to_numeric(df[col], errors="coerce")
        if series.notna().sum() == 0:
            continue
        if series.nunique(dropna=True) <= 1:
            continue
        cols.append(col)
    return cols


def select_compact_features(df: pd.DataFrame, max_features: int = 24) -> List[str]:
    """Prioritize scientifically interpretable time, frequency, and causal-ratio features."""
    all_cols = select_sensor_feature_columns(df)
    priority_prefixes = (
        "rms_max",
        "rms_mean",
        "rms_std_across_ch",
        "kurtosis_max",
        "kurtosis_mean",
        "crest_factor_max",
        "crest_factor_mean",
        "impulse_factor_max",
        "shape_factor_max",
        "peak_to_peak_max",
        "variance_max",
        "skewness_max",
        "spectral_energy_max",
        "spectral_centroid_hz_mean",
        "spectral_bandwidth_hz_mean",
        "spectral_entropy_mean",
        "spectral_kurtosis_max",
        "band_ratio_0_1000hz_max",
        "band_ratio_1000_3000hz_max",
        "band_ratio_3000_6000hz_max",
        "band_ratio_6000_10000hz_max",
    )
    selected: List[str] = []
    # First take exact priority matches
    for name in priority_prefixes:
        if name in all_cols and name not in selected:
            selected.append(name)
    # Then add causal early-life ratios (strong cross-run invariance!)
    for col in all_cols:
        if col.endswith("_ratio_to_early") and col not in selected:
            selected.append(col)
    # Then add causal rolling means
    for col in all_cols:
        if col.endswith("_roll_mean") and col not in selected:
            selected.append(col)
    if not selected:
        selected = all_cols
    return selected[:max_features]


@dataclass
class FailureRiskRandomForest:
    """Wrapper around RandomForestClassifier with preprocessing and explainability."""

    feature_columns: List[str] = field(default_factory=list)
    n_estimators: int = 200
    max_depth: Optional[int] = 6
    min_samples_leaf: int = 5
    class_weight: Any = "balanced_subsample"
    random_state: int = 42
    decision_threshold: float = 0.50
    pipeline_: Optional[Pipeline] = None
    is_fitted_: bool = False
    train_class_counts_: Dict[str, int] = field(default_factory=dict)

    def _build_pipeline(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=self.n_estimators,
                        max_depth=self.max_depth,
                        min_samples_leaf=self.min_samples_leaf,
                        class_weight=self.class_weight,
                        random_state=self.random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    def fit(self, df: pd.DataFrame, target_col: str) -> "FailureRiskRandomForest":
        """Fit Random Forest pipeline on non-censored, pre-failure labeled rows."""
        if df is None or df.empty:
            raise ValueError("Cannot train Random Forest on an empty DataFrame.")
        if target_col not in df.columns:
            raise ValueError(f"Target column not found: {target_col}")

        work = df.dropna(subset=[target_col]).copy()
        if "is_post_failure" in work.columns:
            work = work[~work["is_post_failure"].fillna(False).astype(bool)]
        if "censoring_flag" in work.columns:
            work = work[work["censoring_flag"].fillna(0).astype(int) == 0]

        if work.empty:
            raise ValueError("No valid non-censored labeled rows available for training.")

        if not self.feature_columns:
            self.feature_columns = select_compact_features(work)

        missing = [c for c in self.feature_columns if c not in work.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")

        X = work[self.feature_columns].replace([np.inf, -np.inf], np.nan)
        y = work[target_col].astype(int).to_numpy()
        unique_classes, counts = np.unique(y, return_counts=True)
        self.train_class_counts_ = {str(int(c)): int(n) for c, n in zip(unique_classes, counts)}

        if len(unique_classes) < 2:
            raise ValueError(
                f"Training split contains only class(es) {unique_classes.tolist()}; "
                "need both normal (0) and at-risk (1) examples."
            )

        self.pipeline_ = self._build_pipeline()
        self.pipeline_.fit(X, y)
        self.is_fitted_ = True
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return estimated class-1 (at-risk) probabilities."""
        if not self.is_fitted_ or self.pipeline_ is None:
            raise RuntimeError("Model must be fitted before predict_proba.")
        if df.empty:
            return np.array([], dtype=np.float64)
        missing = [c for c in self.feature_columns if c not in df.columns]
        if missing:
            raise ValueError(f"Prediction input missing feature columns: {missing}")
        X = df[self.feature_columns].replace([np.inf, -np.inf], np.nan)
        proba = self.pipeline_.predict_proba(X)
        if proba.shape[1] == 2:
            return proba[:, 1]
        return np.zeros(len(df), dtype=np.float64)

    def predict(self, df: pd.DataFrame, threshold: Optional[float] = None) -> np.ndarray:
        thr = self.decision_threshold if threshold is None else float(threshold)
        return (self.predict_proba(df) >= thr).astype(int)

    def get_feature_importances(self) -> pd.DataFrame:
        """Return Gini-based feature importances sorted descending."""
        if not self.is_fitted_ or self.pipeline_ is None:
            raise RuntimeError("Model must be fitted first.")
        clf = self.pipeline_.named_steps["clf"]
        df_imp = pd.DataFrame(
            {
                "feature": self.feature_columns,
                "importance": clf.feature_importances_,
            }
        )
        return df_imp.sort_values("importance", ascending=False).reset_index(drop=True)

    def compute_permutation_importance(
        self,
        df: pd.DataFrame,
        target_col: str,
        n_repeats: int = 10,
        scoring: str = "average_precision",
    ) -> pd.DataFrame:
        """Compute permutation importance on a held-out evaluation DataFrame.

        Note: Feature importance reflects predictive association in the model,
        NOT physical causation of bearing failure.
        """
        if not self.is_fitted_ or self.pipeline_ is None:
            raise RuntimeError("Model must be fitted first.")
        work = df.dropna(subset=[target_col]).copy()
        if work.empty or work[target_col].nunique() < 2:
            return pd.DataFrame(columns=["feature", "importance_mean", "importance_std"])
        X = work[self.feature_columns].replace([np.inf, -np.inf], np.nan)
        y = work[target_col].astype(int).to_numpy()
        perm = permutation_importance(
            self.pipeline_,
            X,
            y,
            n_repeats=n_repeats,
            random_state=self.random_state,
            scoring=scoring,
            n_jobs=-1,
        )
        return (
            pd.DataFrame(
                {
                    "feature": self.feature_columns,
                    "importance_mean": perm.importances_mean,
                    "importance_std": perm.importances_std,
                }
            )
            .sort_values("importance_mean", ascending=False)
            .reset_index(drop=True)
        )


def tune_random_forest_chronological(
    train_df: pd.DataFrame,
    target_col: str,
    feature_columns: List[str],
    random_state: int = 42,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Lightweight time-respecting hyperparameter selection using inner experiment/chronological holdout."""
    from sklearn.metrics import average_precision_score

    grid = list(
        ParameterGrid(
            {
                "n_estimators": [150, 300],
                "max_depth": [4, 6, 10],
                "min_samples_leaf": [5, 10],
            }
        )
    )

    exps = sorted(train_df["experiment_id"].unique())
    best_params: Dict[str, Any] = {"n_estimators": 200, "max_depth": 6, "min_samples_leaf": 5}
    best_score = -1.0
    history: List[Dict[str, Any]] = []

    for params in grid:
        scores: List[float] = []
        if len(exps) >= 2:
            for val_exp in exps:
                sub_tr = train_df[train_df["experiment_id"] != val_exp]
                sub_va = train_df[train_df["experiment_id"] == val_exp].dropna(subset=[target_col])
                if sub_tr[target_col].nunique() < 2 or sub_va[target_col].nunique() < 2:
                    continue
                m = FailureRiskRandomForest(
                    feature_columns=feature_columns,
                    random_state=random_state,
                    **params,
                )
                m.fit(sub_tr, target_col)
                p = m.predict_proba(sub_va)
                scores.append(float(average_precision_score(sub_va[target_col].astype(int), p)))
        else:
            ordered = train_df.sort_values("timestamp").dropna(subset=[target_col])
            split_idx = int(len(ordered) * 0.7)
            sub_tr, sub_va = ordered.iloc[:split_idx], ordered.iloc[split_idx:]
            if sub_tr[target_col].nunique() >= 2 and sub_va[target_col].nunique() >= 2:
                m = FailureRiskRandomForest(
                    feature_columns=feature_columns,
                    random_state=random_state,
                    **params,
                )
                m.fit(sub_tr, target_col)
                p = m.predict_proba(sub_va)
                scores.append(float(average_precision_score(sub_va[target_col].astype(int), p)))

        mean_ap = float(np.mean(scores)) if scores else 0.0
        history.append({**params, "val_pr_auc": round(mean_ap, 4)})
        if mean_ap > best_score:
            best_score = mean_ap
            best_params = dict(params)

    return best_params, history
