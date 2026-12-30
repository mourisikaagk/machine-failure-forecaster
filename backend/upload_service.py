"""Secure dataset upload, strict validation, preview & preprocessing service.

Supports:
1. Pre-extracted IMS-format vibration feature CSV (must contain timestamp/datetime, machine_id, rms, ...)
2. Generic vibration monitoring CSV (timestamp/datetime, machine_id/machineID, vibration)
3. Legacy Azure PdM format CSV (datetime, machineID, volt, rotate, pressure, vibration)

Rejects invalid file types, oversized files, missing required columns, empty files, or unparseable timestamps
with clear, actionable error messages.
"""
from datetime import datetime
import io
from pathlib import Path
import uuid

import numpy as np
import pandas as pd
from werkzeug.utils import secure_filename

from config import ALLOWED_EXTENSIONS, MAX_CONTENT_LENGTH, UPLOADS_DIR

# Accepted alias mappings so users aren't blocked by trivial casing differences
COL_ALIASES = {
    "datetime": "timestamp",
    "time": "timestamp",
    "date": "timestamp",
    "machineID": "machine_id",
    "machine": "machine_id",
    "bearing_id": "machine_id",
    "bearing": "machine_id",
    "vib_rms": "rms",
}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _canonicalize_columns(df):
    rename = {}
    for c in df.columns:
        clean = str(c).strip()
        if clean != c:
            rename[c] = clean
        if clean in COL_ALIASES and COL_ALIASES[clean] not in df.columns:
            rename[c] = COL_ALIASES[clean]
    return df.rename(columns=rename)


def _detect_schema(cols):
    s = set(cols)
    if {"timestamp", "machine_id", "rms", "kurtosis", "peak_to_peak"}.issubset(s):
        return "ims_features", []
    if {"timestamp", "machine_id", "rms"}.issubset(s):
        return "vibration_rms_csv", []
    if {"timestamp", "machine_id", "volt", "rotate", "pressure", "vibration"}.issubset(s):
        return "legacy_pdm", []
    if {"timestamp", "machine_id", "vibration"}.issubset(s):
        return "vibration_generic_csv", []

    missing = []
    if "timestamp" not in s:
        missing.append("timestamp (or datetime)")
    if "machine_id" not in s:
        missing.append("machine_id (or machineID / bearing_id)")
    if not ({"rms", "vibration"} & s):
        missing.append("rms OR vibration (or legacy set: volt, rotate, pressure, vibration)")
    return None, missing


def validate_upload_bytes(raw_bytes, original_filename):
    """Strictly validate uploaded file bytes and return structured report + preview."""
    if not original_filename:
        return {"valid": False, "errors": ["No filename provided."]}
    if not allowed_file(original_filename):
        return {
            "valid": False,
            "errors": [f"Unsupported file type. Allowed extensions: {', '.join(sorted(ALLOWED_EXTENSIONS))}."],
        }
    if len(raw_bytes) == 0:
        return {"valid": False, "errors": ["Uploaded file is empty."]}
    if len(raw_bytes) > MAX_CONTENT_LENGTH:
        mb = MAX_CONTENT_LENGTH / (1024 * 1024)
        return {"valid": False, "errors": [f"File exceeds maximum allowed size ({mb:.0f} MB)."]}

    sep = "\t" if original_filename.lower().endswith(".tsv") else ","
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes), sep=sep)
    except Exception as exc:
        return {"valid": False, "errors": [f"Could not parse file as delimited text: {exc}"]}

    if df.empty or len(df.columns) == 0:
        return {"valid": False, "errors": ["File contains no data rows or column headers."]}

    orig_cols = [str(c).strip() for c in df.columns]
    df = _canonicalize_columns(df)
    schema_type, missing_cols = _detect_schema(df.columns)

    errors = []
    warnings = []
    if missing_cols:
        errors.append(
            "Missing required columns: " + ", ".join(missing_cols) + ". "
            "Supported formats: (1) IMS features CSV (timestamp, machine_id, rms, kurtosis, peak_to_peak...), "
            "(2) Vibration CSV (timestamp, machine_id, rms or vibration), or "
            "(3) Legacy PdM CSV (datetime, machineID, volt, rotate, pressure, vibration)."
        )

    # Check missing values per column
    missing_counts = {str(k): int(v) for k, v in df.isna().sum().items() if int(v) > 0}
    total_missing = int(df.isna().sum().sum())
    if total_missing > 0:
        warnings.append(f"Detected {total_missing} missing cell(s) across {len(missing_counts)} column(s).")

    # Check duplicate rows
    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        warnings.append(f"Detected {dup_count} duplicate row(s) — duplicates will be removed during processing.")

    # Check timestamp parsing
    invalid_ts = 0
    ts_start, ts_end = None, None
    if "timestamp" in df.columns:
        parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce", format="mixed")
        invalid_ts = int(parsed_ts.isna().sum())
        if invalid_ts == len(df):
            errors.append("All values in the timestamp/datetime column are invalid or unparseable.")
        elif invalid_ts > 0:
            warnings.append(f"Detected {invalid_ts} invalid timestamp row(s) — these rows will be dropped during processing.")
        valid_ts = parsed_ts.dropna()
        if not valid_ts.empty:
            ts_start = valid_ts.min().strftime("%Y-%m-%d %H:%M:%S")
            ts_end = valid_ts.max().strftime("%Y-%m-%d %H:%M:%S")

    # Machine summary
    machine_count = int(df["machine_id"].nunique()) if "machine_id" in df.columns else 0
    if "machine_id" in df.columns and machine_count == 0:
        errors.append("No valid machine/bearing identifiers found in machine_id column.")

    # Check numeric signal values
    num_check_cols = [c for c in ("rms", "vibration", "volt", "rotate", "pressure") if c in df.columns]
    for col in num_check_cols:
        coerced = pd.to_numeric(df[col], errors="coerce")
        bad_num = int((coerced.isna() & df[col].notna()).sum())
        if bad_num > 0:
            warnings.append(f"Column '{col}' has {bad_num} non-numeric value(s).")

    # Save staged preview safely if valid
    token = None
    safe_name = secure_filename(original_filename) or "upload.csv"
    if not errors:
        token = uuid.uuid4().hex
        staged_path = UPLOADS_DIR / f"staged_{token}_{safe_name}"
        staged_path.write_bytes(raw_bytes)

    preview_df = df.head(10).replace({np.nan: None})
    preview_rows = preview_df.to_dict(orient="records")

    return {
        "valid": len(errors) == 0,
        "token": token,
        "filename": safe_name,
        "file_size_bytes": len(raw_bytes),
        "schema_type": schema_type,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": orig_cols,
        "canonical_columns": list(df.columns),
        "machine_count": machine_count,
        "start_time": ts_start,
        "end_time": ts_end,
        "missing_values_total": total_missing,
        "missing_values_by_col": missing_counts,
        "invalid_timestamps": invalid_ts,
        "duplicate_rows": dup_count,
        "errors": errors,
        "warnings": warnings,
        "preview": preview_rows,
    }


def _find_staged_file(token):
    if not token or not token.isalnum():
        return None
    matches = list(UPLOADS_DIR.glob(f"staged_{token}_*"))
    return matches[0] if matches else None


def preprocess_uploaded_df(df, schema_type):
    """Preprocess an uploaded DataFrame into the unified feature structure without fabricating missing sensors."""
    df = _canonicalize_columns(df).copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", format="mixed")
    df = df.dropna(subset=["timestamp", "machine_id"]).drop_duplicates()
    df["machine_id"] = df["machine_id"].astype(str).str.strip()
    df = df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)

    if "experiment" not in df.columns:
        df["experiment"] = "Uploaded"
    if "machine_label" not in df.columns:
        df["machine_label"] = df["machine_id"].apply(lambda x: f"Machine {x}")
    if "axes_available" not in df.columns:
        df["axes_available"] = "Single axis (uploaded)"
    if "defect_type" not in df.columns:
        df["defect_type"] = "Unknown (uploaded)"
    if "failed_bearing" not in df.columns:
        df["failed_bearing"] = 0

    # If generic vibration or legacy PdM, derive strictly causal rolling features
    if schema_type in ("vibration_rms_csv", "vibration_generic_csv", "legacy_pdm"):
        if "rms" not in df.columns and "vibration" in df.columns:
            df["rms"] = pd.to_numeric(df["vibration"], errors="coerce")
        else:
            df["rms"] = pd.to_numeric(df["rms"], errors="coerce")
        df = df.dropna(subset=["rms"])

        parts = []
        for mid, g in df.groupby("machine_id", sort=False):
            g = g.sort_values("timestamp").copy()
            dt_sec = g["timestamp"].diff().dt.total_seconds().fillna(0.0).clip(lower=0.0)
            g["elapsed_hours"] = (g["timestamp"] - g["timestamp"].iloc[0]).dt.total_seconds() / 3600.0
            g["operating_hours"] = dt_sec.cumsum() / 3600.0
            g["snapshot_idx"] = np.arange(len(g), dtype=int)

            # Statistical features from causal rolling windows (NO frequency domain computed without sampling rate!)
            win = max(3, min(12, len(g) // 4 or 3))
            g["std"] = g["rms"].rolling(win, min_periods=1).std().fillna(0.0)
            g["variance"] = g["std"] ** 2
            g["peak"] = g["rms"].rolling(win, min_periods=1).max()
            g["peak_to_peak"] = g["rms"].rolling(win, min_periods=1).apply(lambda s: s.max() - s.min(), raw=True).fillna(0.0)
            g["mean_abs"] = g["rms"].abs()
            g["crest_factor"] = (g["peak"] / g["rms"].clip(lower=1e-9)).fillna(1.0)
            g["shape_factor"] = (g["rms"] / g["mean_abs"].clip(lower=1e-9)).fillna(1.0)
            g["impulse_factor"] = (g["peak"] / g["mean_abs"].clip(lower=1e-9)).fillna(1.0)
            g["skewness"] = g["rms"].rolling(win, min_periods=3).skew().fillna(0.0) if len(g) >= 3 else 0.0
            g["kurtosis"] = g["rms"].rolling(win, min_periods=4).kurt().fillna(0.0) if len(g) >= 4 else 0.0

            # Leave frequency-domain & temperature fields honestly NaN when sampling info is absent
            for fc in ("dominant_freq_hz", "spectral_centroid_hz", "spectral_energy",
                       "band_low_energy", "band_mid_energy", "band_high_energy", "band_vhf_energy",
                       "bpfo_amp", "bpfi_amp", "bsf_amp", "ftf_amp",
                       "rms_x", "rms_y", "kurtosis_x", "kurtosis_y", "p2p_x", "p2p_y",
                       "temperature", "sampling_rate_hz"):
                if fc not in g.columns:
                    g[fc] = np.nan

            base_n = min(30, max(5, len(g) // 5))
            base_rms = max(float(g["rms"].iloc[:base_n].median()), 1e-9)
            base_std = max(float(g["rms"].iloc[:base_n].std()), 1e-6)
            g["rms_baseline_ratio"] = g["rms"] / base_rms
            g["rms_zscore"] = ((g["rms"] - base_rms) / base_std).clip(-15, 50)
            g["rms_roll6"] = g["rms"].rolling(6, min_periods=1).mean()
            g["rms_roll18"] = g["rms"].rolling(18, min_periods=1).mean()
            g["rms_roll36"] = g["rms"].rolling(36, min_periods=1).mean()
            g["rms_roll18_std"] = g["rms"].rolling(18, min_periods=1).std().fillna(0.0)
            g["kurtosis_roll6"] = g["kurtosis"].rolling(6, min_periods=1).mean()
            g["p2p_roll6"] = g["peak_to_peak"].rolling(6, min_periods=1).mean()
            g["spectral_energy_roll6"] = np.nan
            g["peak_to_peak_baseline_ratio"] = g["peak_to_peak"] / max(float(g["peak_to_peak"].iloc[:base_n].median()), 1e-6)
            g["peak_to_peak_zscore"] = 0.0
            g["kurtosis_baseline_ratio"] = 1.0
            g["kurtosis_zscore"] = 0.0
            g["crest_factor_baseline_ratio"] = g["crest_factor"] / max(float(g["crest_factor"].iloc[:base_n].median()), 1e-6)
            g["crest_factor_zscore"] = 0.0
            g["spectral_energy_baseline_ratio"] = np.nan
            g["spectral_energy_zscore"] = np.nan
            dt_op = (g["operating_hours"] - g["operating_hours"].shift(6)).replace(0, np.nan)
            g["rms_roc_1h"] = ((g["rms_roll6"] - g["rms_roll6"].shift(6)) / dt_op).fillna(0.0)
            g["rms_roc_3h"] = 0.0
            g["energy_roc_1h"] = np.nan
            g["rms_ratio_smooth"] = g["rms_roll6"] / base_rms
            g["health_index"] = np.clip(100.0 - 45.0 * np.clip(g["rms_ratio_smooth"] - 1.0, 0.0, 2.2), 0.0, 100.0)
            g["abnormal_vibration"] = (g["rms_zscore"] > 3.5).astype(int)
            g["true_rul_hours"] = np.nan
            parts.append(g)
        df = pd.concat(parts, ignore_index=True)
    else:
        # Full IMS features CSV — ensure numeric & causal columns exist
        if "abnormal_vibration" not in df.columns and "rms_zscore" in df.columns:
            df["abnormal_vibration"] = (df["rms_zscore"] > 3.5).astype(int)
        if "snapshot_idx" not in df.columns:
            df["snapshot_idx"] = df.groupby("machine_id").cumcount()

    return df


def commit_staged_upload(token, custom_name=None):
    """Process a previously validated staged file and persist a clean processed CSV."""
    staged = _find_staged_file(token)
    if not staged or not staged.exists():
        raise FileNotFoundError("Staged upload token not found or expired. Please upload the file again.")

    orig_name = staged.name.split("_", 2)[2]
    sep = "\t" if orig_name.lower().endswith(".tsv") else ","
    raw_df = pd.read_csv(staged, sep=sep)
    canon_df = _canonicalize_columns(raw_df)
    schema_type, missing = _detect_schema(canon_df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    processed_df = preprocess_uploaded_df(raw_df, schema_type)
    if processed_df.empty:
        raise ValueError("No valid rows remained after removing invalid timestamps and missing signals.")

    out_name = f"processed_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.csv"
    out_path = UPLOADS_DIR / out_name
    processed_df.to_csv(out_path, index=False, float_format="%.6g")

    # Clean up staged raw file
    try:
        staged.unlink(missing_ok=True)
    except Exception:
        pass

    return {
        "processed_path": str(out_path),
        "processed_filename": out_name,
        "display_name": (custom_name or orig_name).strip()[:120],
        "original_filename": orig_name,
        "schema_type": schema_type,
        "df": processed_df,
    }
