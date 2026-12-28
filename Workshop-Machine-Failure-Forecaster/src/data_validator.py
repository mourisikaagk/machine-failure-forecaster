"""Dataset validation module for NASA IMS Bearing Dataset.

Checks file integrity, timestamp parsing, duplicate timestamps, ordering,
recording gaps, sample/channel counts, non-finite values, and produces
structured JSON/CSV validation reports and a provenance manifest.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config_utils import load_config, resolve_path, setup_logger
from src.data_loader import discover_experiments, list_experiment_recordings, load_recording_file

logger = setup_logger(__name__)


def compute_sha256(filepath: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hash of a file without modifying it."""
    digest = hashlib.sha256()
    with filepath.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().upper()


def validate_recording_dataframe(df: pd.DataFrame, expected_columns: Optional[List[str]] = None) -> Dict[str, Any]:
    """Validate an in-memory recording/feature DataFrame (useful for unit tests and replay)."""
    if df is None or df.empty:
        return {
            "is_valid": False,
            "row_count": 0,
            "issues": ["Dataset is empty."],
            "duplicate_timestamps": 0,
            "missing_values": 0,
            "non_finite_values": 0,
        }

    issues: List[str] = []
    if expected_columns:
        missing_cols = [c for c in expected_columns if c not in df.columns]
        if missing_cols:
            issues.append(f"Missing columns: {missing_cols}")

    dup_ts = 0
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        invalid_ts = int(ts.isna().sum())
        if invalid_ts > 0:
            issues.append(f"Invalid timestamps: {invalid_ts}")
        if "experiment_id" in df.columns:
            dup_ts = int(df.duplicated(subset=["experiment_id", "timestamp"]).sum())
        else:
            dup_ts = int(ts.duplicated().sum())
        if dup_ts > 0:
            issues.append(f"Duplicate timestamps: {dup_ts}")

    numeric_df = df.select_dtypes(include=[np.number])
    missing_vals = int(df.isna().sum().sum())
    non_finite_vals = int(np.sum(~np.isfinite(numeric_df.to_numpy(dtype=np.float64)))) if not numeric_df.empty else 0

    if missing_vals > 0:
        issues.append(f"Missing values detected: {missing_vals}")
    if non_finite_vals > 0:
        issues.append(f"Non-finite numeric values detected: {non_finite_vals}")

    return {
        "is_valid": len(issues) == 0,
        "row_count": int(len(df)),
        "issues": issues,
        "duplicate_timestamps": dup_ts,
        "missing_values": missing_vals,
        "non_finite_values": non_finite_vals,
    }


def _fast_inspect_file(filepath: Path, expected_channels: int, expected_samples: int) -> Dict[str, Any]:
    """Quickly verify a file's shape, readability, and numeric integrity."""
    try:
        arr, meta = load_recording_file(
            filepath,
            expected_channels=expected_channels,
            expected_samples=expected_samples,
        )
        meta["global_min"] = float(np.nanmin(arr))
        meta["global_max"] = float(np.nanmax(arr))
        meta["error"] = ""
        return meta
    except Exception as exc:
        return {
            "filename": filepath.name,
            "n_samples": 0,
            "n_channels": 0,
            "non_finite_count": 0,
            "is_valid": False,
            "issues": str(exc),
            "global_min": np.nan,
            "global_max": np.nan,
            "error": str(exc),
        }


def validate_experiment_timestamps(
    records: List[Dict[str, Any]],
    gap_threshold_minutes: float = 30.0,
) -> Dict[str, Any]:
    """Audit timestamp integrity, ordering, duplicates, and recording gaps within one experiment."""
    if not records:
        return {
            "invalid_timestamps": 0,
            "duplicate_timestamps": 0,
            "out_of_order_count": 0,
            "gap_count": 0,
            "max_gap_hours": 0.0,
            "median_interval_minutes": 0.0,
            "start_timestamp": None,
            "end_timestamp": None,
            "calendar_duration_hours": 0.0,
            "gaps": [],
        }

    df = pd.DataFrame(records)
    invalid_ts = int(df["timestamp"].isna().sum())
    valid_df = df.dropna(subset=["timestamp"]).copy()
    valid_df["timestamp"] = pd.to_datetime(valid_df["timestamp"])

    # Check ordering in raw sorted-by-filename sequence
    out_of_order = int((valid_df["timestamp"].diff().dt.total_seconds() < 0).sum())
    dup_ts = int(valid_df["timestamp"].duplicated().sum())

    ordered = valid_df.sort_values("timestamp").reset_index(drop=True)
    deltas_min = ordered["timestamp"].diff().dt.total_seconds() / 60.0
    gap_mask = deltas_min > gap_threshold_minutes
    gaps = []
    for idx in ordered.index[gap_mask]:
        gaps.append(
            {
                "from": str(ordered.loc[idx - 1, "timestamp"]),
                "to": str(ordered.loc[idx, "timestamp"]),
                "gap_hours": round(float(deltas_min.loc[idx] / 60.0), 3),
            }
        )

    duration_hours = float((ordered["timestamp"].iloc[-1] - ordered["timestamp"].iloc[0]).total_seconds() / 3600.0)
    median_interval = float(deltas_min.dropna().median()) if len(ordered) > 1 else 0.0
    max_gap_hours = float((deltas_min.max() or 0.0) / 60.0) if len(ordered) > 1 else 0.0

    return {
        "invalid_timestamps": invalid_ts,
        "duplicate_timestamps": dup_ts,
        "out_of_order_count": out_of_order,
        "gap_count": len(gaps),
        "max_gap_hours": round(max_gap_hours, 3),
        "median_interval_minutes": round(median_interval, 3),
        "start_timestamp": str(ordered["timestamp"].iloc[0]),
        "end_timestamp": str(ordered["timestamp"].iloc[-1]),
        "calendar_duration_hours": round(duration_hours, 3),
        "gaps": gaps,
    }


def run_full_validation(
    config: Optional[Dict[str, Any]] = None,
    verify_every_file_contents: bool = True,
    max_files_per_experiment: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate all discovered NASA IMS experiments and persist reports and manifest."""
    cfg = config or load_config()
    discovered = discover_experiments(cfg)
    expected_samples = int(cfg["dataset"]["expected_samples_per_file"])
    gap_threshold = float(cfg["dataset"].get("gap_threshold_minutes", 30.0))

    raw_zip = resolve_path(cfg["paths"]["raw_zip"])
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    file_rows: List[Dict[str, Any]] = []
    experiment_summaries: Dict[str, Any] = {}
    total_files = 0
    total_valid = 0
    total_invalid = 0

    for exp_id, exp_meta in discovered.items():
        logger.info("Validating experiment %s (%d files)...", exp_id, exp_meta["file_count"])
        entries = list_experiment_recordings(exp_id, cfg)
        if max_files_per_experiment is not None:
            entries = entries[:max_files_per_experiment]

        exp_records: List[Dict[str, Any]] = []
        valid_count = 0
        invalid_count = 0
        corrupt_files: List[Dict[str, str]] = []

        for idx, entry in enumerate(entries):
            if verify_every_file_contents:
                fmeta = _fast_inspect_file(entry.filepath, entry.expected_channels, expected_samples)
            else:
                fmeta = {
                    "n_samples": expected_samples,
                    "n_channels": entry.expected_channels,
                    "non_finite_count": 0,
                    "is_valid": entry.file_size_bytes > 0 and entry.timestamp is not None,
                    "issues": "" if (entry.file_size_bytes > 0 and entry.timestamp is not None) else "empty_or_bad_ts",
                    "global_min": np.nan,
                    "global_max": np.nan,
                    "error": "",
                }

            if entry.timestamp is None:
                fmeta["is_valid"] = False
                fmeta["issues"] = (fmeta["issues"] + "; invalid_timestamp").strip("; ")

            if fmeta["is_valid"]:
                valid_count += 1
            else:
                invalid_count += 1
                corrupt_files.append({"filename": entry.filename, "issues": fmeta["issues"]})

            row = {
                "experiment_id": exp_id,
                "filename": entry.filename,
                "filepath": str(entry.filepath),
                "timestamp": entry.timestamp,
                "file_size_bytes": entry.file_size_bytes,
                "expected_channels": entry.expected_channels,
                "n_samples": fmeta["n_samples"],
                "n_channels": fmeta["n_channels"],
                "non_finite_count": fmeta["non_finite_count"],
                "is_valid": bool(fmeta["is_valid"]),
                "issues": fmeta["issues"],
            }
            exp_records.append(row)
            file_rows.append(row)

            if verify_every_file_contents and (idx + 1) % 500 == 0:
                logger.info("  %s: validated %d / %d files", exp_id, idx + 1, len(entries))

        ts_summary = validate_experiment_timestamps(exp_records, gap_threshold_minutes=gap_threshold)
        total_files += len(entries)
        total_valid += valid_count
        total_invalid += invalid_count

        experiment_summaries[exp_id] = {
            "folder": exp_meta["relative_folder"],
            "total_files": len(entries),
            "valid_files": valid_count,
            "invalid_files": invalid_count,
            "expected_channels": exp_meta["expected_channels"],
            "channel_to_bearing": exp_meta["channel_to_bearing"],
            "documented_outcome": exp_meta["documented_outcome"],
            "endpoint_type": exp_meta["endpoint_type"],
            "corrupt_or_flagged_files": corrupt_files[:50],
            **ts_summary,
        }

    inventory_df = pd.DataFrame(file_rows)
    if not inventory_df.empty:
        inventory_df["timestamp"] = pd.to_datetime(inventory_df["timestamp"])
        inventory_df = inventory_df.sort_values(["experiment_id", "timestamp", "filename"]).reset_index(drop=True)
        inventory_df.to_csv(manifests_dir / "file_inventory.csv", index=False)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": cfg["dataset"]["name"],
        "sampling_rate_hz": int(cfg["dataset"]["sampling_rate_hz"]),
        "expected_samples_per_file": expected_samples,
        "snapshot_duration_sec_exact": round(expected_samples / float(cfg["dataset"]["sampling_rate_hz"]), 4),
        "raw_archive_exists": raw_zip.exists(),
        "raw_archive_bytes": raw_zip.stat().st_size if raw_zip.exists() else 0,
        "raw_archive_sha256": compute_sha256(raw_zip) if raw_zip.exists() else None,
        "total_experiments": len(experiment_summaries),
        "total_files": total_files,
        "total_valid_files": total_valid,
        "total_invalid_files": total_invalid,
        "verified_every_file_contents": verify_every_file_contents,
        "experiments": experiment_summaries,
        "feature_availability_note": (
            "NASA IMS provides raw accelerometer vibration waveforms and filename timestamps only. "
            "Per-timestamp temperature, variable load, operating hours counter, and maintenance reset "
            "events are NOT present in the dataset."
        ),
    }

    report_path = results_dir / "validation_report.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    manifest = {
        "project": cfg["project"]["name"],
        "project_code": cfg["project"]["code"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_url": cfg["dataset"]["source_url"],
        "alternative_url": cfg["dataset"]["alt_url"],
        "documentation_url": cfg["dataset"]["docs_url"],
        "raw_zip_path": str(cfg["paths"]["raw_zip"]),
        "raw_zip_sha256": report["raw_archive_sha256"],
        "raw_zip_size_bytes": report["raw_archive_bytes"],
        "raw_data_modified": False,
        "experiments": {
            exp_id: {
                "folder": summary["folder"],
                "total_files": summary["total_files"],
                "valid_files": summary["valid_files"],
                "channels": summary["expected_channels"],
                "start": summary["start_timestamp"],
                "end": summary["end_timestamp"],
                "documented_outcome": summary["documented_outcome"],
            }
            for exp_id, summary in experiment_summaries.items()
        },
        "processing_history": [
            {
                "step": "raw_ingestion_validation",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "total_valid_files": total_valid,
                "total_invalid_files": total_invalid,
            }
        ],
    }
    manifest_path = manifests_dir / "data_source_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    logger.info("Validation report saved to %s", report_path)
    logger.info("Data source manifest saved to %s", manifest_path)
    return report
