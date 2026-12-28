"""Preprocessing utilities preserving experiment boundaries and temporal integrity.

Builds clean time-indexed recording manifests, detects recording gaps, computes
elapsed calendar and active recording times, and exposes a reset-boundary helper
for isolated software testing (AT-01) without fabricating NASA maintenance resets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config_utils import load_config, resolve_path, setup_logger

logger = setup_logger(__name__)


def add_temporal_columns(
    df: pd.DataFrame,
    gap_threshold_minutes: float = 30.0,
    reset_col: Optional[str] = None,
) -> pd.DataFrame:
    """Add strictly chronological temporal columns within each experiment.

    If `reset_col` is provided (e.g., inside isolated AT-01 unit tests with an
    explicit synthetic maintenance_event flag), resets segment counters at each
    maintenance boundary so elapsed usage counters restart correctly.
    For genuine NASA IMS data, `reset_col` should remain None because NASA does
    not supply maintenance reset logs.
    """
    if df.empty:
        return df.copy()

    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    out = out.dropna(subset=["timestamp"]).copy()
    out = out.sort_values(["experiment_id", "timestamp"]).reset_index(drop=True)

    segments: List[pd.DataFrame] = []
    for exp_id, grp in out.groupby("experiment_id", sort=False):
        g = grp.copy().reset_index(drop=True)
        delta_min = g["timestamp"].diff().dt.total_seconds() / 60.0
        g["delta_minutes"] = delta_min.fillna(0.0)
        g["is_gap_after_downtime"] = g["delta_minutes"] > gap_threshold_minutes

        # Total elapsed calendar hours since start of experiment
        t0 = g["timestamp"].iloc[0]
        g["elapsed_calendar_hours"] = (g["timestamp"] - t0).dt.total_seconds() / 3600.0

        # Cumulative active recording hours (caps downtime gaps at median normal interval)
        normal_deltas = delta_min.dropna()
        normal_deltas = normal_deltas[normal_deltas <= gap_threshold_minutes]
        fallback_interval_min = float(normal_deltas.median()) if not normal_deltas.empty else 10.0
        active_step_min = np.where(g["is_gap_after_downtime"], fallback_interval_min, g["delta_minutes"])
        active_step_min[0] = 0.0
        g["elapsed_active_hours"] = np.cumsum(active_step_min) / 60.0

        if reset_col and reset_col in g.columns:
            reset_flag = g[reset_col].fillna(False).astype(bool)
            g["lifecycle_segment"] = reset_flag.cumsum().astype(int)
            # Restart elapsed time and segment index at each maintenance reset
            seg_elapsed = np.zeros(len(g), dtype=np.float64)
            seg_active = np.zeros(len(g), dtype=np.float64)
            for seg_id, seg_idx in g.groupby("lifecycle_segment").groups.items():
                idx_list = list(seg_idx)
                t_seg0 = g.loc[idx_list[0], "timestamp"]
                seg_elapsed[idx_list] = (g.loc[idx_list, "timestamp"] - t_seg0).dt.total_seconds() / 3600.0
                steps = active_step_min[idx_list].copy()
                steps[0] = 0.0
                seg_active[idx_list] = np.cumsum(steps) / 60.0
            g["hours_since_reset"] = seg_elapsed
            g["active_hours_since_reset"] = seg_active
        else:
            g["lifecycle_segment"] = 0
            g["hours_since_reset"] = g["elapsed_calendar_hours"]
            g["active_hours_since_reset"] = g["elapsed_active_hours"]

        g["recording_index"] = np.arange(len(g), dtype=int)
        segments.append(g)

    result = pd.concat(segments, ignore_index=True)
    return result


def build_processed_manifest(
    inventory_csv: Optional[Path | str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Filter valid recordings from inventory, add temporal metadata, and save to data/processed/."""
    cfg = config or load_config()
    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"])
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    inv_path = Path(inventory_csv) if inventory_csv else manifests_dir / "file_inventory.csv"
    if not inv_path.exists():
        raise FileNotFoundError(f"Inventory file not found: {inv_path}")

    df = pd.read_csv(inv_path)
    total_rows = len(df)
    if "is_valid" in df.columns:
        valid_df = df[df["is_valid"] == True].copy()  # noqa: E712
    else:
        valid_df = df.copy()

    # Drop duplicate timestamps per experiment if any exist, keeping first valid occurrence
    valid_df["timestamp"] = pd.to_datetime(valid_df["timestamp"], errors="coerce")
    valid_df = valid_df.dropna(subset=["timestamp"])
    valid_df = valid_df.sort_values(["experiment_id", "timestamp", "filename"])
    dup_count = int(valid_df.duplicated(subset=["experiment_id", "timestamp"], keep="first").sum())
    if dup_count > 0:
        logger.warning("Dropping %d duplicate timestamps during manifest preprocessing.", dup_count)
        valid_df = valid_df.drop_duplicates(subset=["experiment_id", "timestamp"], keep="first")

    gap_threshold = float(cfg["dataset"].get("gap_threshold_minutes", 30.0))
    processed_df = add_temporal_columns(valid_df, gap_threshold_minutes=gap_threshold, reset_col=None)

    out_path = processed_dir / "recording_manifest.csv"
    processed_df.to_csv(out_path, index=False)
    logger.info(
        "Saved processed manifest: %d valid recordings (from %d total) to %s",
        len(processed_df),
        total_rows,
        out_path,
    )
    return processed_df
