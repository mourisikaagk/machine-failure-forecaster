"""Transparent derived failure-labeling module for run-to-failure experiments.

CRITICAL DATA-INTEGRITY NOTICE:
The NASA IMS Bearing Dataset does NOT provide timestamped failure labels or
maintenance reset events. Instead, the NASA Readme documents the bearing failure
mode found at the end of each run-to-failure experiment.

Labels produced by this module are DERIVED RESEARCH LABELS computed strictly as:
    time_to_endpoint_hours = endpoint_timestamp - recording_timestamp
    is_at_risk_{H}h = 1 if (not censored and 0 <= time_to_endpoint_hours <= H) else 0

Incomplete or right-censored runs are marked `censoring_flag = 1` and excluded
from supervised negative labels inside the horizon window so they never pollute
training data with false negatives.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from src.config_utils import load_config, resolve_path, setup_logger

logger = setup_logger(__name__)


def create_derived_failure_labels(
    features_df: pd.DataFrame,
    horizons_hours: Optional[Iterable[float]] = None,
    endpoint_overrides: Optional[Dict[str, Optional[pd.Timestamp]]] = None,
    experiment_endpoint_types: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Attach derived run-to-failure countdown and binary horizon labels.

    Parameters
    ----------
    features_df:
        DataFrame with at least `experiment_id` and `timestamp` columns.
    horizons_hours:
        Prediction horizons in hours (e.g., [1, 3, 6]).
    endpoint_overrides:
        Optional mapping experiment_id -> explicit endpoint timestamp (or None
        to indicate a right-censored run with no observed failure).
    experiment_endpoint_types:
        Mapping experiment_id -> 'run_to_failure' or 'right_censored'.
    """
    if features_df.empty:
        return features_df.copy()

    horizons = sorted(float(h) for h in (horizons_hours or [1, 3, 6]))
    ep_types = experiment_endpoint_types or {}
    ep_overrides = endpoint_overrides or {}

    out_parts: List[pd.DataFrame] = []
    for exp_id, grp in features_df.groupby("experiment_id", sort=False):
        g = grp.copy()
        g["timestamp"] = pd.to_datetime(g["timestamp"], errors="coerce")
        g = g.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

        exp_type = ep_types.get(exp_id, "run_to_failure")
        if exp_id in ep_overrides:
            endpoint_ts = ep_overrides[exp_id]
            if endpoint_ts is None:
                exp_type = "right_censored"
            else:
                endpoint_ts = pd.Timestamp(endpoint_ts)
        else:
            endpoint_ts = g["timestamp"].max() if exp_type == "run_to_failure" else None

        is_censored = (exp_type != "run_to_failure") or (endpoint_ts is None)
        g["censoring_flag"] = int(is_censored)
        g["label_source"] = "derived_from_documented_endpoint" if not is_censored else "right_censored_unlabeled"

        if is_censored:
            g["endpoint_timestamp"] = pd.NaT
            g["time_to_endpoint_hours"] = np.nan
            g["is_post_failure"] = False
            g["rul_fraction"] = np.nan
            for h in horizons:
                h_tag = int(h) if float(h).is_integer() else str(h).replace(".", "p")
                g[f"label_at_risk_{h_tag}h"] = np.nan
                g[f"label_valid_{h_tag}h"] = False
        else:
            g["endpoint_timestamp"] = endpoint_ts
            tte_hours = (endpoint_ts - g["timestamp"]).dt.total_seconds() / 3600.0
            g["time_to_endpoint_hours"] = tte_hours
            # Guard against post-failure measurements leaking into earlier predictions (NFR-01)
            g["is_post_failure"] = tte_hours < 0.0
            total_span = max(float((endpoint_ts - g["timestamp"].min()).total_seconds() / 3600.0), 1e-9)
            g["rul_fraction"] = np.clip(tte_hours / total_span, 0.0, 1.0)

            for h in horizons:
                h_tag = int(h) if float(h).is_integer() else str(h).replace(".", "p")
                col_name = f"label_at_risk_{h_tag}h"
                valid_col = f"label_valid_{h_tag}h"
                # Strictly exclude post-failure rows from labeled examples
                valid_mask = ~g["is_post_failure"]
                labels = np.where((tte_hours >= 0.0) & (tte_hours <= h), 1.0, 0.0)
                labels = np.where(valid_mask, labels, np.nan)
                g[col_name] = labels
                g[valid_col] = valid_mask

        out_parts.append(g)

    result = pd.concat(out_parts, ignore_index=True)
    return result


def summarize_label_distribution(labeled_df: pd.DataFrame, horizons_hours: Iterable[float]) -> pd.DataFrame:
    """Summarize positive/negative counts and class imbalance for each experiment and horizon."""
    rows: List[Dict[str, Any]] = []
    for h in horizons_hours:
        h_tag = int(h) if float(h).is_integer() else str(h).replace(".", "p")
        col = f"label_at_risk_{h_tag}h"
        if col not in labeled_df.columns:
            continue
        for exp_id, grp in labeled_df.groupby("experiment_id"):
            valid = grp[col].dropna()
            n_total = len(grp)
            n_valid = len(valid)
            n_pos = int((valid == 1).sum())
            n_neg = int((valid == 0).sum())
            rows.append(
                {
                    "horizon_hours": float(h),
                    "experiment_id": exp_id,
                    "total_recordings": n_total,
                    "valid_labeled": n_valid,
                    "positive_at_risk": n_pos,
                    "negative_normal": n_neg,
                    "positive_rate_pct": round(100.0 * n_pos / max(n_valid, 1), 2),
                    "censored_count": int((grp["censoring_flag"] == 1).sum()),
                    "post_failure_excluded": int(grp["is_post_failure"].sum()),
                }
            )
    return pd.DataFrame(rows)


def run_labeling_pipeline(
    features_csv: Optional[Path | str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Load extracted vibration features, apply derived horizon labels, and save."""
    cfg = config or load_config()
    f_path = Path(features_csv) if features_csv else resolve_path(cfg["paths"]["features_csv"])
    if not f_path.exists():
        raise FileNotFoundError(f"Features CSV not found: {f_path}")

    df = pd.read_csv(f_path)
    horizons = cfg["labeling"].get("horizons_hours", [1, 3, 6])
    ep_types = {
        exp_id: exp_cfg.get("endpoint_type", "run_to_failure")
        for exp_id, exp_cfg in cfg["dataset"]["experiments"].items()
    }

    labeled = create_derived_failure_labels(
        df,
        horizons_hours=horizons,
        experiment_endpoint_types=ep_types,
    )

    out_path = resolve_path(cfg["paths"]["labeled_features_csv"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labeled.to_csv(out_path, index=False)

    summary = summarize_label_distribution(labeled, horizons)
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(results_dir / "label_distribution.csv", index=False)

    logger.info("Saved labeled features (%d rows) to %s", len(labeled), out_path)
    return labeled
