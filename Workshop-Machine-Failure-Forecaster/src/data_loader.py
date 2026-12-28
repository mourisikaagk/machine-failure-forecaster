"""Data loader for the genuine NASA IMS Bearing Dataset.

Reads original ASCII vibration snapshot recordings strictly read-only without
modifying raw files. Preserves experiment boundaries and extracts timestamps
from filenames according to the documented NASA IMS naming convention.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config_utils import load_config, resolve_path, setup_logger

logger = setup_logger(__name__)

TIMESTAMP_REGEX = re.compile(r"^\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}$")


@dataclass(frozen=True)
class RecordingEntry:
    """Metadata descriptor for a single vibration snapshot file."""

    experiment_id: str
    filename: str
    filepath: Path
    timestamp: Optional[datetime]
    file_size_bytes: int
    expected_channels: int
    documented_outcome: str


def parse_timestamp_from_filename(filename: str, fmt: str = "%Y.%m.%d.%H.%M.%S") -> Optional[datetime]:
    """Parse recording timestamp from an IMS snapshot filename.

    Returns None if the filename does not match the expected timestamp pattern.
    """
    if not filename:
        return None
    try:
        return datetime.strptime(filename.strip(), fmt)
    except ValueError:
        return None


def resolve_experiment_dir(extracted_root: Path, configured_folder: str) -> Optional[Path]:
    """Locate an experiment folder beneath the extracted IMS root."""
    candidate = extracted_root / configured_folder
    if candidate.exists() and candidate.is_dir():
        return candidate
    return None


def discover_experiments(config: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    """Return metadata about configured experiment directories actually present on disk."""
    cfg = config or load_config()
    extracted_root = resolve_path(cfg["paths"]["extracted_root"])
    discovered: Dict[str, Dict[str, Any]] = {}

    for exp_id, exp_cfg in cfg["dataset"]["experiments"].items():
        exp_dir = resolve_experiment_dir(extracted_root, exp_cfg["folder"])
        if exp_dir is None:
            logger.warning("Experiment directory not found for %s: %s", exp_id, extracted_root / exp_cfg["folder"])
            continue
        files = sorted(f for f in exp_dir.iterdir() if f.is_file() and not f.name.startswith("._"))
        discovered[exp_id] = {
            "experiment_id": exp_id,
            "folder": str(exp_dir),
            "relative_folder": exp_cfg["folder"],
            "file_count": len(files),
            "expected_channels": int(exp_cfg["expected_channels"]),
            "channel_to_bearing": dict(exp_cfg["channel_to_bearing"]),
            "documented_outcome": exp_cfg["documented_outcome"],
            "failed_bearings": list(exp_cfg["failed_bearings"]),
            "failed_channels": list(exp_cfg["failed_channels"]),
            "endpoint_type": exp_cfg["endpoint_type"],
        }
    return discovered


def list_experiment_recordings(
    experiment_id: str,
    config: Optional[Dict[str, Any]] = None,
) -> List[RecordingEntry]:
    """List all recording files for a given experiment without modifying raw data."""
    cfg = config or load_config()
    exp_cfg = cfg["dataset"]["experiments"].get(experiment_id)
    if exp_cfg is None:
        raise ValueError(f"Unknown experiment_id: {experiment_id}")

    extracted_root = resolve_path(cfg["paths"]["extracted_root"])
    exp_dir = resolve_experiment_dir(extracted_root, exp_cfg["folder"])
    if exp_dir is None:
        raise FileNotFoundError(f"Experiment folder missing for {experiment_id}: {extracted_root / exp_cfg['folder']}")

    ts_fmt = cfg["dataset"].get("timestamp_format", "%Y.%m.%d.%H.%M.%S")
    entries: List[RecordingEntry] = []

    for fpath in sorted(p for p in exp_dir.iterdir() if p.is_file() and not p.name.startswith("._")):
        ts = parse_timestamp_from_filename(fpath.name, ts_fmt)
        entries.append(
            RecordingEntry(
                experiment_id=experiment_id,
                filename=fpath.name,
                filepath=fpath,
                timestamp=ts,
                file_size_bytes=fpath.stat().st_size,
                expected_channels=int(exp_cfg["expected_channels"]),
                documented_outcome=exp_cfg["documented_outcome"],
            )
        )
    return entries


def load_recording_file(
    filepath: Path | str,
    expected_channels: Optional[int] = None,
    expected_samples: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load a single ASCII whitespace/tab-delimited vibration snapshot into a float64 array.

    Returns (signal_array, quality_meta). Raises ValueError on empty or unreadable files.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Recording file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Recording file is empty: {path.name}")

    try:
        arr = np.loadtxt(path, dtype=np.float64)
    except Exception as exc:
        raise ValueError(f"Failed to parse ASCII recording {path.name}: {exc}") from exc

    if arr.size == 0:
        raise ValueError(f"Recording contains zero numeric values: {path.name}")
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)

    n_samples, n_channels = arr.shape
    non_finite_count = int(np.sum(~np.isfinite(arr)))

    issues: List[str] = []
    if expected_channels is not None and n_channels != expected_channels:
        issues.append(f"expected_channels={expected_channels}, found={n_channels}")
    if expected_samples is not None and n_samples != expected_samples:
        issues.append(f"expected_samples={expected_samples}, found={n_samples}")
    if non_finite_count > 0:
        issues.append(f"non_finite_values={non_finite_count}")

    meta = {
        "filename": path.name,
        "n_samples": int(n_samples),
        "n_channels": int(n_channels),
        "non_finite_count": non_finite_count,
        "is_valid": len(issues) == 0,
        "issues": "; ".join(issues),
    }
    return arr, meta


def load_recording_dataframe(
    filepath: Path | str,
    experiment_id: str,
    config: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Load one recording snapshot as a labelled DataFrame with time index in seconds."""
    cfg = config or load_config()
    exp_cfg = cfg["dataset"]["experiments"].get(experiment_id, {})
    fs = float(cfg["dataset"]["sampling_rate_hz"])
    arr, meta = load_recording_file(
        filepath,
        expected_channels=exp_cfg.get("expected_channels"),
        expected_samples=cfg["dataset"].get("expected_samples_per_file"),
    )
    if not meta["is_valid"]:
        logger.warning("Quality warning loading %s (%s): %s", experiment_id, meta["filename"], meta["issues"])

    ch_map = exp_cfg.get("channel_to_bearing", {})
    cols = []
    for idx in range(1, arr.shape[1] + 1):
        ch_key = f"ch_{idx}"
        bearing_label = ch_map.get(ch_key, ch_key)
        cols.append(f"{ch_key}_{bearing_label}")

    df = pd.DataFrame(arr, columns=cols)
    df.insert(0, "time_sec", np.arange(arr.shape[0], dtype=np.float64) / fs)
    return df


def build_inventory_dataframe(config: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """Build a complete file inventory across all discovered experiments."""
    cfg = config or load_config()
    discovered = discover_experiments(cfg)
    rows: List[Dict[str, Any]] = []
    for exp_id in discovered:
        for entry in list_experiment_recordings(exp_id, cfg):
            rows.append(
                {
                    "experiment_id": entry.experiment_id,
                    "filename": entry.filename,
                    "filepath": str(entry.filepath),
                    "timestamp": entry.timestamp,
                    "file_size_bytes": entry.file_size_bytes,
                    "expected_channels": entry.expected_channels,
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values(["experiment_id", "timestamp", "filename"]).reset_index(drop=True)
    return df
