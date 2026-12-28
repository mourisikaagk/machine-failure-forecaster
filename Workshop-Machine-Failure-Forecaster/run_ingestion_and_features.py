"""Reproducible single-pass ingestion, validation, preprocessing, and feature extraction.

Reads all genuine NASA IMS ASCII vibration recordings read-only, validates every
file's shape and numeric integrity, writes provenance manifests and validation
reports, and extracts time- and frequency-domain features into:
  - data/features/channel_features.csv
  - data/features/vibration_features.csv

Use:
    python run_ingestion_and_features.py
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.config_utils import load_config, resolve_path, setup_logger
from src.data_loader import discover_experiments, list_experiment_recordings
from src.data_validator import compute_sha256, validate_experiment_timestamps
from src.feature_engineering import (
    _aggregate_recording_features,
    add_causal_baseline_features,
    extract_signal_features,
)
from src.preprocessing import add_temporal_columns

logger = setup_logger("ingestion_pipeline")


def _fast_load_ascii(filepath: Path) -> np.ndarray:
    """Fast read of tab/whitespace-delimited numeric ASCII matrix using C parser."""
    df = pd.read_csv(filepath, sep=r"\s+", header=None, engine="c", dtype=np.float64)
    return df.to_numpy(dtype=np.float64)


def main() -> None:
    t_start = time.time()
    cfg = load_config()

    expected_samples = int(cfg["dataset"]["expected_samples_per_file"])
    fs = float(cfg["dataset"]["sampling_rate_hz"])
    gap_threshold = float(cfg["dataset"].get("gap_threshold_minutes", 30.0))
    bands = [tuple(b) for b in cfg["features"].get("fft_bands_hz", [[0, 1000], [1000, 3000], [3000, 6000], [6000, 10000]])]

    raw_zip = resolve_path(cfg["paths"]["raw_zip"])
    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"])
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    features_dir = resolve_path(cfg["paths"]["features_dir"])
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    for d in (manifests_dir, processed_dir, features_dir, results_dir):
        d.mkdir(parents=True, exist_ok=True)

    discovered = discover_experiments(cfg)
    if not discovered:
        raise RuntimeError("No extracted NASA IMS experiment folders found. Check config.yaml paths.")

    inventory_rows: List[Dict[str, Any]] = []
    experiment_summaries: Dict[str, Any] = {}
    channel_rows_all: List[Dict[str, Any]] = []
    recording_rows_all: List[Dict[str, Any]] = []

    total_files = 0
    total_valid = 0
    total_invalid = 0
    total_shutdown_like = 0

    # Pre-compute SHA-256 of untouched raw archive
    logger.info("Computing SHA-256 hash of untouched raw archive: %s", raw_zip)
    raw_sha = compute_sha256(raw_zip) if raw_zip.exists() else None
    raw_size = raw_zip.stat().st_size if raw_zip.exists() else 0

    for exp_id, exp_meta in discovered.items():
        entries = list_experiment_recordings(exp_id, cfg)
        ch_map = exp_meta["channel_to_bearing"]
        failed_channels = set(exp_meta["failed_channels"])
        expected_ch = int(exp_meta["expected_channels"])

        logger.info("Processing %s (%d files, %d channels)...", exp_id, len(entries), expected_ch)
        exp_t0 = time.time()

        # First build chronological temporal table for this experiment
        inv_meta = pd.DataFrame(
            [
                {
                    "experiment_id": e.experiment_id,
                    "filename": e.filename,
                    "filepath": str(e.filepath),
                    "timestamp": e.timestamp,
                    "file_size_bytes": e.file_size_bytes,
                    "expected_channels": e.expected_channels,
                }
                for e in entries
            ]
        )
        inv_meta["timestamp"] = pd.to_datetime(inv_meta["timestamp"])
        inv_meta = add_temporal_columns(inv_meta, gap_threshold_minutes=gap_threshold, reset_col=None)

        exp_inv_rows: List[Dict[str, Any]] = []
        valid_count = 0
        invalid_count = 0
        shutdown_count = 0
        corrupt_files: List[Dict[str, str]] = []
        shutdown_files: List[str] = []

        for idx, meta_row in inv_meta.iterrows():
            fpath = Path(str(meta_row["filepath"]))
            fname = str(meta_row["filename"])
            ts = meta_row["timestamp"]

            issues: List[str] = []
            non_finite_count = 0
            n_samples = 0
            n_channels = 0
            is_valid = True
            is_shutdown_like = False

            if meta_row["file_size_bytes"] <= 0:
                is_valid = False
                issues.append("empty_file")
                arr = None
            elif pd.isna(ts):
                is_valid = False
                issues.append("invalid_timestamp")
                arr = None
            else:
                try:
                    arr = _fast_load_ascii(fpath)
                    if arr.ndim == 1:
                        arr = arr.reshape(-1, 1)
                    n_samples, n_channels = int(arr.shape[0]), int(arr.shape[1])
                    non_finite_count = int(np.sum(~np.isfinite(arr)))
                    if n_samples != expected_samples:
                        issues.append(f"expected_samples={expected_samples}, found={n_samples}")
                    if n_channels != expected_ch:
                        issues.append(f"expected_channels={expected_ch}, found={n_channels}")
                    if non_finite_count > 0:
                        issues.append(f"non_finite_values={non_finite_count}")
                    if issues:
                        is_valid = False
                except Exception as exc:
                    is_valid = False
                    issues.append(f"read_error:{exc}")
                    arr = None

            if is_valid and arr is not None:
                valid_count += 1
                max_rms = float(np.max(np.sqrt(np.mean(arr ** 2, axis=0))))
                if max_rms < 0.01:
                    is_shutdown_like = True
                    shutdown_count += 1
                    shutdown_files.append(fname)

                rec_ch_rows: List[Dict[str, Any]] = []
                for ch_idx in range(arr.shape[1]):
                    ch_key = f"ch_{ch_idx + 1}"
                    bearing_label = ch_map.get(ch_key, ch_key)
                    feats = extract_signal_features(arr[:, ch_idx], sampling_rate_hz=fs, bands_hz=bands)
                    ch_row = {
                        "experiment_id": exp_id,
                        "filename": fname,
                        "timestamp": ts,
                        "channel": ch_key,
                        "bearing_label": bearing_label,
                        "is_documented_failed_channel": ch_key in failed_channels,
                        "elapsed_calendar_hours": float(meta_row["elapsed_calendar_hours"]),
                        "elapsed_active_hours": float(meta_row["elapsed_active_hours"]),
                        **feats,
                    }
                    rec_ch_rows.append(ch_row)
                    channel_rows_all.append(ch_row)

                agg_row = _aggregate_recording_features(rec_ch_rows, meta_row.to_dict())
                agg_row["is_shutdown_like"] = bool(is_shutdown_like)
                recording_rows_all.append(agg_row)
            else:
                invalid_count += 1
                corrupt_files.append({"filename": fname, "issues": "; ".join(issues)})

            row_inv = {
                "experiment_id": exp_id,
                "filename": fname,
                "filepath": str(fpath),
                "timestamp": ts,
                "file_size_bytes": int(meta_row["file_size_bytes"]),
                "expected_channels": expected_ch,
                "n_samples": n_samples,
                "n_channels": n_channels,
                "non_finite_count": non_finite_count,
                "is_valid": bool(is_valid),
                "is_shutdown_like": bool(is_shutdown_like),
                "issues": "; ".join(issues),
                "elapsed_calendar_hours": float(meta_row["elapsed_calendar_hours"]),
                "elapsed_active_hours": float(meta_row["elapsed_active_hours"]),
                "delta_minutes": float(meta_row["delta_minutes"]),
                "is_gap_after_downtime": bool(meta_row["is_gap_after_downtime"]),
                "recording_index": int(meta_row["recording_index"]),
                "lifecycle_segment": int(meta_row["lifecycle_segment"]),
                "hours_since_reset": float(meta_row["hours_since_reset"]),
            }
            exp_inv_rows.append(row_inv)
            inventory_rows.append(row_inv)

            if (idx + 1) % 500 == 0 or (idx + 1) == len(inv_meta):
                logger.info(
                    "  %s: %d / %d files processed (%.1fs elapsed)",
                    exp_id,
                    idx + 1,
                    len(inv_meta),
                    time.time() - exp_t0,
                )

        ts_summary = validate_experiment_timestamps(exp_inv_rows, gap_threshold_minutes=gap_threshold)
        total_files += len(inv_meta)
        total_valid += valid_count
        total_invalid += invalid_count
        total_shutdown_like += shutdown_count

        experiment_summaries[exp_id] = {
            "folder": exp_meta["relative_folder"],
            "total_files": int(len(inv_meta)),
            "valid_files": int(valid_count),
            "invalid_files": int(invalid_count),
            "shutdown_near_zero_files": int(shutdown_count),
            "shutdown_filenames": shutdown_files,
            "expected_channels": expected_ch,
            "channel_to_bearing": ch_map,
            "documented_outcome": exp_meta["documented_outcome"],
            "endpoint_type": exp_meta["endpoint_type"],
            "corrupt_or_flagged_files": corrupt_files[:50],
            **ts_summary,
        }

    # Save inventory & processed manifest
    inv_df = pd.DataFrame(inventory_rows).sort_values(["experiment_id", "timestamp", "filename"]).reset_index(drop=True)
    inv_df.to_csv(manifests_dir / "file_inventory.csv", index=False)
    valid_manifest = inv_df[inv_df["is_valid"] == True].copy()  # noqa: E712
    valid_manifest.to_csv(processed_dir / "recording_manifest.csv", index=False)

    # Save unified + per-channel features
    rec_df = pd.DataFrame(recording_rows_all).sort_values(["experiment_id", "timestamp"]).reset_index(drop=True)
    rec_df = add_causal_baseline_features(rec_df)
    rec_df.to_csv(resolve_path(cfg["paths"]["features_csv"]), index=False)

    ch_df = pd.DataFrame(channel_rows_all).sort_values(["experiment_id", "timestamp", "channel"]).reset_index(drop=True)
    ch_df.to_csv(features_dir / "channel_features.csv", index=False)

    # Save validation report
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": cfg["dataset"]["name"],
        "sampling_rate_hz": int(fs),
        "expected_samples_per_file": expected_samples,
        "snapshot_duration_sec_exact": round(expected_samples / fs, 4),
        "raw_archive_exists": raw_zip.exists(),
        "raw_archive_bytes": raw_size,
        "raw_archive_sha256": raw_sha,
        "total_experiments": len(experiment_summaries),
        "total_files": int(total_files),
        "total_valid_files": int(total_valid),
        "total_invalid_files": int(total_invalid),
        "total_shutdown_near_zero_files": int(total_shutdown_like),
        "verified_every_file_contents": True,
        "experiments": experiment_summaries,
        "readme_discrepancy_note": (
            "The official NASA Readme states 4,448 files for Set No. 3 (ending 2004-04-04 19:01:57). "
            "Actual extracted archive 3rd_test.rar extracts to folder '4th_test/txt' containing 6,324 files "
            "ending 2004-04-18 02:42:55 (4,477 files through 2004-04-04 and 1,847 additional files afterward)."
        ),
        "feature_availability_note": (
            "NASA IMS provides raw accelerometer vibration waveforms and filename timestamps only. "
            "Per-timestamp temperature, variable load, operating hours counter, and maintenance reset "
            "events are NOT present in the dataset."
        ),
    }
    with (results_dir / "validation_report.json").open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    # Save provenance manifest
    manifest = {
        "project": cfg["project"]["name"],
        "project_code": cfg["project"]["code"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_url": cfg["dataset"]["source_url"],
        "alternative_url": cfg["dataset"]["alt_url"],
        "documentation_url": cfg["dataset"]["docs_url"],
        "raw_zip_path": str(cfg["paths"]["raw_zip"]),
        "raw_zip_sha256": raw_sha,
        "raw_zip_size_bytes": raw_size,
        "raw_data_modified": False,
        "experiments": {
            eid: {
                "folder": s["folder"],
                "total_files": s["total_files"],
                "valid_files": s["valid_files"],
                "invalid_files": s["invalid_files"],
                "shutdown_near_zero_files": s["shutdown_near_zero_files"],
                "channels": s["expected_channels"],
                "start": s["start_timestamp"],
                "end": s["end_timestamp"],
                "documented_outcome": s["documented_outcome"],
            }
            for eid, s in experiment_summaries.items()
        },
        "processing_history": [
            {
                "step": "raw_ingestion_validation_and_feature_extraction",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "total_files": int(total_files),
                "total_valid_files": int(total_valid),
                "total_invalid_files": int(total_invalid),
                "unified_feature_rows": int(len(rec_df)),
                "unified_feature_cols": int(rec_df.shape[1]),
                "channel_feature_rows": int(len(ch_df)),
                "runtime_seconds": round(time.time() - t_start, 2),
            }
        ],
    }
    with (manifests_dir / "data_source_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    logger.info(
        "DONE in %.1fs! Valid=%d/%d, Shutdown-like=%d, Features=%dx%d, ChannelRows=%d",
        time.time() - t_start,
        total_valid,
        total_files,
        total_shutdown_like,
        len(rec_df),
        rec_df.shape[1],
        len(ch_df),
    )


if __name__ == "__main__":
    main()
