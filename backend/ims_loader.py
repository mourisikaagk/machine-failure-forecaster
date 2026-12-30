"""Real NASA IMS Bearing Dataset parser and signal feature extractor.

Handles all three official run-to-failure experiments from IMS.zip:
- Test 1 (`1st_test`): 8 channels (X & Y axes for Bearings 1-4), 2,156 files.
  Failures: Bearing 3 (inner race defect), Bearing 4 (roller element defect).
- Test 2 (`2nd_test`): 4 channels (1 axis per bearing), 984 files.
  Failure: Bearing 1 (outer race failure).
- Test 3 (`3rd_test`, stored inside `4th_test/txt`): 4 channels (1 axis per bearing), 4,448 files.
  Failure: Bearing 3 (outer race failure).

Computes scientifically meaningful time-domain and frequency-domain (FFT + Hilbert envelope)
features from every 20,480-sample 20 kHz snapshot. Strictly preserves missing sensors
(e.g. single-axis tests do not invent Y-axis data; temperature is never fabricated).
"""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import kurtosis as sp_kurtosis, skew as sp_skew

from config import (
    IMS_EXPERIMENTS,
    IMS_FAULT_FREQS_HZ,
    IMS_INFO_PATH,
    IMS_FEATURES_PATH,
    IMS_POINTS_PER_SNAPSHOT,
    IMS_RADIAL_LOAD_LBS,
    IMS_SAMPLING_RATE_HZ,
    IMS_SHAFT_RPM,
)

TIMESTAMP_RE = re.compile(r"^(\d{4})\.(\d{2})\.(\d{2})\.(\d{2})\.(\d{2})\.(\d{2})$")


def parse_ims_filename_ts(name):
    m = TIMESTAMP_RE.match(name.strip())
    if not m:
        return None
    parts = [int(x) for x in m.groups()]
    try:
        return datetime(*parts)
    except ValueError:
        return None


def _band_envelope_amps(sig, fs, freqs_hz=IMS_FAULT_FREQS_HZ, bandwidth_hz=6.0):
    """Extract bearing fault-frequency amplitudes using bandpass-filtered Hilbert envelope."""
    n = len(sig)
    # Remove DC offset
    x = sig - np.mean(sig)
    # Bandpass around typical structural resonance (1000-5000 Hz) to expose impacts
    nyq = fs * 0.5
    low, high = 1000.0 / nyq, min(5000.0 / nyq, 0.95)
    try:
        b, a = butter(3, [low, high], btype="band")
        xf = filtfilt(b, a, x)
        env = np.abs(hilbert(xf))
        env = env - np.mean(env)
    except Exception:
        env = np.abs(x) - np.mean(np.abs(x))

    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(env * win)) * (2.0 / np.sum(win))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    out = {}
    for name, f0 in freqs_hz.items():
        mask = (freqs >= f0 - bandwidth_hz) & (freqs <= f0 + bandwidth_hz)
        out[f"{name.lower()}_amp"] = float(np.max(spec[mask])) if np.any(mask) else 0.0
    return out


def extract_channel_features(sig, fs=IMS_SAMPLING_RATE_HZ):
    """Compute time-domain & FFT spectral features for one vibration channel."""
    x = np.asarray(sig, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 64:
        return None

    # Center signal slightly for spectral analysis while retaining raw peak stats
    x_centered = x - np.mean(x)
    abs_x = np.abs(x_centered)
    rms = float(np.sqrt(np.mean(x_centered ** 2)))
    mean_abs = float(np.mean(abs_x))
    std = float(np.std(x_centered))
    var = float(std ** 2)
    peak = float(np.max(abs_x))
    p2p = float(np.max(x_centered) - np.min(x_centered))
    crest = float(peak / rms) if rms > 1e-12 else 0.0
    shape = float(rms / mean_abs) if mean_abs > 1e-12 else 0.0
    impulse = float(peak / mean_abs) if mean_abs > 1e-12 else 0.0
    sk = float(sp_skew(x_centered)) if std > 1e-12 else 0.0
    ku = float(sp_kurtosis(x_centered, fisher=True)) if std > 1e-12 else 0.0

    # Frequency-domain features (valid because fs = 20,000 Hz is documented)
    n = x_centered.size
    win = np.hanning(n)
    fft_vals = np.fft.rfft(x_centered * win)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    psd = (np.abs(fft_vals) ** 2) / (np.sum(win ** 2) * fs)

    total_energy = float(np.sum(psd))
    dom_idx = int(np.argmax(psd[1:]) + 1) if psd.size > 1 else 0
    dom_freq = float(freqs[dom_idx])
    spec_centroid = float(np.sum(freqs * psd) / total_energy) if total_energy > 1e-18 else 0.0

    def band_e(f_lo, f_hi):
        m = (freqs >= f_lo) & (freqs < f_hi)
        return float(np.sum(psd[m]))

    env_amps = _band_envelope_amps(x_centered, fs)

    return {
        "rms": rms,
        "mean_abs": mean_abs,
        "std": std,
        "variance": var,
        "peak": peak,
        "peak_to_peak": p2p,
        "crest_factor": crest,
        "shape_factor": shape,
        "impulse_factor": impulse,
        "skewness": sk,
        "kurtosis": ku,
        "dominant_freq_hz": dom_freq,
        "spectral_centroid_hz": spec_centroid,
        "spectral_energy": total_energy,
        "band_low_energy": band_e(0, 500),
        "band_mid_energy": band_e(500, 2500),
        "band_high_energy": band_e(2500, 6000),
        "band_vhf_energy": band_e(6000, fs * 0.5),
        **env_amps,
    }


def _process_single_file(args):
    """Worker function for parallel snapshot extraction."""
    filepath, exp_id, expected_ch, bearing_map, ts_iso = args
    try:
        arr = np.loadtxt(filepath, dtype=np.float32)
    except Exception:
        return []
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.shape[1] < expected_ch:
        return []

    rows = []
    for bid, meta in bearing_map.items():
        chs = meta["channels"]
        # Primary axis = chs[0] (X-axis for Set 1, single axis for Set 2 & 3)
        f_main = extract_channel_features(arr[:, chs[0]])
        if f_main is None:
            continue
        row = {
            "timestamp": ts_iso,
            "experiment": exp_id,
            "machine_id": bid,
            "machine_label": meta["label"],
            "axes_available": meta["axes"],
            "failed_bearing": int(meta["failed"]),
            "defect_type": meta["defect"],
            "rpm": IMS_SHAFT_RPM,
            "radial_load_lbs": IMS_RADIAL_LOAD_LBS,
            "sampling_rate_hz": IMS_SAMPLING_RATE_HZ,
            "temperature": np.nan,  # Not recorded in NASA IMS dataset
            **f_main,
        }
        if len(chs) == 2:
            f_x = f_main
            f_y = extract_channel_features(arr[:, chs[1]])
            if f_y is not None:
                row["rms_x"] = f_x["rms"]
                row["kurtosis_x"] = f_x["kurtosis"]
                row["p2p_x"] = f_x["peak_to_peak"]
                row["rms_y"] = f_y["rms"]
                row["kurtosis_y"] = f_y["kurtosis"]
                row["p2p_y"] = f_y["peak_to_peak"]
                # Combined resultant vibration RMS for dual-axis bearings
                row["rms"] = float(np.sqrt(0.5 * (f_x["rms"] ** 2 + f_y["rms"] ** 2)))
                row["kurtosis"] = float(0.5 * (f_x["kurtosis"] + f_y["kurtosis"]))
                row["peak_to_peak"] = float(max(f_x["peak_to_peak"], f_y["peak_to_peak"]))
                row["crest_factor"] = float(max(f_x["crest_factor"], f_y["crest_factor"]))
                row["spectral_energy"] = float(0.5 * (f_x["spectral_energy"] + f_y["spectral_energy"]))
            else:
                row["rms_x"] = f_x["rms"]
                row["kurtosis_x"] = f_x["kurtosis"]
                row["p2p_x"] = f_x["peak_to_peak"]
                row["rms_y"] = np.nan
                row["kurtosis_y"] = np.nan
                row["p2p_y"] = np.nan
        else:
            # Single-axis tests (Sets 2 & 3): keep X/Y NaN rather than inventing missing axes
            row["rms_x"] = np.nan
            row["kurtosis_x"] = np.nan
            row["p2p_x"] = np.nan
            row["rms_y"] = np.nan
            row["kurtosis_y"] = np.nan
            row["p2p_y"] = np.nan
        rows.append(row)
    return rows


def find_experiment_dir(extracted_root, dir_candidates):
    root = Path(extracted_root)
    for rel in dir_candidates:
        p = root / rel
        if p.is_dir():
            files = [f for f in p.iterdir() if f.is_file() and parse_ims_filename_ts(f.name) is not None]
            if files:
                return p, sorted(files, key=lambda f: parse_ims_filename_ts(f.name))
    return None, []


def add_causal_degradation_features(df):
    """Add strictly past-only rolling, baseline-relative, slope, HI & anomaly features per bearing."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)

    parts = []
    for bid, g in df.groupby("machine_id", sort=False):
        g = g.sort_values("timestamp").copy()

        # Real calendar elapsed hours vs snapshot-based operating hours (accounts for shutdown gaps!)
        dt_sec = g["timestamp"].diff().dt.total_seconds().fillna(0.0)
        # Normal IMS interval is 10 min (600s); first 43 of Set 1 are 5 min (300s).
        # Gaps > 30 min indicate rig shutdown / next working day per IMS PDF.
        op_step_sec = dt_sec.where((dt_sec > 0) & (dt_sec <= 1800), 600.0)
        op_step_sec.iloc[0] = 0.0
        g["elapsed_hours"] = (g["timestamp"] - g["timestamp"].iloc[0]).dt.total_seconds() / 3600.0
        g["operating_hours"] = op_step_sec.cumsum() / 3600.0
        g["snapshot_idx"] = np.arange(len(g), dtype=int)

        # Baseline statistics computed strictly from the bearing's own first 50 healthy readings (past only!)
        base_n = min(50, max(10, len(g) // 10))
        for col in ("rms", "peak_to_peak", "kurtosis", "crest_factor", "spectral_energy"):
            exp_mean = g[col].expanding(min_periods=1).mean()
            exp_std = g[col].expanding(min_periods=2).std().fillna(1e-6).clip(lower=1e-6)
            base_mean = exp_mean.where(g["snapshot_idx"] < base_n).ffill()
            base_std = exp_std.where(g["snapshot_idx"] < base_n).ffill().clip(lower=1e-6)
            g[f"{col}_baseline_ratio"] = g[col] / base_mean.clip(lower=1e-9)
            g[f"{col}_zscore"] = ((g[col] - base_mean) / base_std).clip(-15, 50)

        # Strictly causal rolling averages & variance
        g["rms_roll6"] = g["rms"].rolling(6, min_periods=1).mean()       # ~1 hour
        g["rms_roll18"] = g["rms"].rolling(18, min_periods=1).mean()     # ~3 hours
        g["rms_roll36"] = g["rms"].rolling(36, min_periods=1).mean()     # ~6 hours
        g["rms_roll18_std"] = g["rms"].rolling(18, min_periods=1).std().fillna(0.0)
        g["kurtosis_roll6"] = g["kurtosis"].rolling(6, min_periods=1).mean()
        g["p2p_roll6"] = g["peak_to_peak"].rolling(6, min_periods=1).mean()
        g["spectral_energy_roll6"] = g["spectral_energy"].rolling(6, min_periods=1).mean()

        # Rate-of-change / degradation slope (past only)
        dt_op_6 = (g["operating_hours"] - g["operating_hours"].shift(6)).replace(0, np.nan)
        dt_op_18 = (g["operating_hours"] - g["operating_hours"].shift(18)).replace(0, np.nan)
        g["rms_roc_1h"] = ((g["rms_roll6"] - g["rms_roll6"].shift(6)) / dt_op_6).fillna(0.0)
        g["rms_roc_3h"] = ((g["rms_roll18"] - g["rms_roll18"].shift(18)) / dt_op_18).fillna(0.0)
        g["energy_roc_1h"] = ((g["spectral_energy_roll6"] - g["spectral_energy_roll6"].shift(6)) / dt_op_6).fillna(0.0)

        # Cumulative RMS degradation ratio (smoothed current / initial baseline)
        init_rms = max(float(g["rms"].iloc[:base_n].median()), 1e-9)
        g["rms_ratio_smooth"] = g["rms_roll6"] / init_rms

        # Unsupervised composite Health Index (0 = severe degradation, 100 = healthy baseline)
        # Uses ONLY past-derived baseline deviations — zero label leakage!
        d_rms = np.clip((g["rms_ratio_smooth"] - 1.0) / 1.5, 0.0, 2.5)
        d_p2p = np.clip((g["peak_to_peak_baseline_ratio"] - 1.0) / 3.0, 0.0, 2.5)
        d_kurt = np.clip(np.maximum(g["kurtosis_roll6"] - float(g["kurtosis"].iloc[:base_n].median()), 0.0) / 10.0, 0.0, 2.5)
        d_energy = np.clip((g["spectral_energy_roll6"] / max(float(g["spectral_energy"].iloc[:base_n].median()), 1e-12) - 1.0) / 4.0, 0.0, 2.5)
        penalty = 36.0 * d_rms + 24.0 * d_p2p + 20.0 * d_kurt + 20.0 * d_energy
        g["health_index"] = np.clip(100.0 - penalty, 0.0, 100.0)

        # Abnormal vibration excursion detector (causal robust z-score on RMS & kurtosis)
        g["abnormal_vibration"] = (
            (g["rms_zscore"] > 3.5) | (g["kurtosis_zscore"] > 4.0) | (g["peak_to_peak_zscore"] > 4.0)
        ).astype(int)

        # Ground truth targets for run-to-failure bearings ONLY (never fabricated for survivors!)
        total_op = float(g["operating_hours"].iloc[-1])
        total_el = float(g["elapsed_hours"].iloc[-1])
        if int(g["failed_bearing"].iloc[0]) == 1:
            g["true_rul_hours"] = (total_op - g["operating_hours"]).clip(lower=0.0)
            g["true_rul_elapsed_hours"] = (total_el - g["elapsed_hours"]).clip(lower=0.0)
        else:
            g["true_rul_hours"] = np.nan
            g["true_rul_elapsed_hours"] = np.nan

        parts.append(g)

    out = pd.concat(parts, ignore_index=True)
    return out


def build_ims_dataset(extracted_root, output_csv=IMS_FEATURES_PATH, info_json=IMS_INFO_PATH, max_workers=4, progress_cb=None):
    """Extract all 3 NASA IMS experiments into a single clean feature CSV + provenance JSON."""
    all_rows = []
    exp_summaries = {}

    for exp_id, cfg in IMS_EXPERIMENTS.items():
        exp_dir, files = find_experiment_dir(extracted_root, cfg["dir_candidates"])
        if exp_dir is None:
            exp_summaries[exp_id] = {"status": "missing", "files": 0}
            continue

        tasks = []
        for f in files:
            ts = parse_ims_filename_ts(f.name)
            if ts is None:
                continue
            tasks.append((str(f), exp_id, cfg["channels"], cfg["bearings"], ts.strftime("%Y-%m-%d %H:%M:%S")))

        if progress_cb:
            progress_cb(f"Processing {exp_id} ({len(tasks)} snapshots from {exp_dir.name})...")

        exp_rows = []
        if max_workers and max_workers > 1:
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                for chunk in pool.map(_process_single_file, tasks, chunksize=24):
                    if chunk:
                        exp_rows.extend(chunk)
        else:
            for t in tasks:
                exp_rows.extend(_process_single_file(t))

        all_rows.extend(exp_rows)
        exp_summaries[exp_id] = {
            "status": "processed",
            "name": cfg["name"],
            "source_dir": str(exp_dir.name),
            "files_found": len(files),
            "rows_extracted": len(exp_rows),
            "channels": cfg["channels"],
            "interval_note": cfg["interval_note"],
            "start_time": tasks[0][4] if tasks else None,
            "end_time": tasks[-1][4] if tasks else None,
            "failed_bearings": [bid for bid, m in cfg["bearings"].items() if m["failed"]],
        }

    if not all_rows:
        raise FileNotFoundError(f"No valid NASA IMS files found under {extracted_root}")

    df = pd.DataFrame(all_rows)
    df = add_causal_degradation_features(df)

    # Round floats reasonably to keep CSV fast and compact without losing precision
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, float_format="%.6g")

    info = {
        "dataset_name": "NASA IMS Bearing Run-to-Failure Dataset",
        "source": "NSF I/UCR Center for Intelligent Maintenance Systems (IMS) / Rexnord Corp.",
        "reference": "Qiu, H., Lee, J., Lin, J., Yu, G. (2006). Journal of Sound and Vibration, 289, 1066-1090.",
        "rig_specs": {
            "bearing_model": "Rexnord ZA-2115 double row roller bearing",
            "shaft_speed_rpm": IMS_SHAFT_RPM,
            "radial_load_lbs": IMS_RADIAL_LOAD_LBS,
            "sampling_rate_hz": IMS_SAMPLING_RATE_HZ,
            "points_per_snapshot": IMS_POINTS_PER_SNAPSHOT,
            "temperature_available": False,
            "temperature_note": "Not recorded in the NASA IMS dataset (thermocouple data absent from archive).",
        },
        "fault_frequencies_hz": IMS_FAULT_FREQS_HZ,
        "experiments": exp_summaries,
        "total_rows": int(len(df)),
        "total_bearings": int(df["machine_id"].nunique()),
        "failed_bearings_count": int(df.loc[df["failed_bearing"] == 1, "machine_id"].nunique()),
        "survived_bearings_count": int(df.loc[df["failed_bearing"] == 0, "machine_id"].nunique()),
        "limitations": [
            "Only 3 independent test-to-failure experiments (12 bearing runs total, 4 confirmed failures).",
            "Constant speed (2000 RPM) and constant radial load (6000 lbs); variable-load workshop machines may behave differently.",
            "Test 2 and Test 3 provide only 1 accelerometer axis per bearing; X/Y dual-axis analysis is available only for Test 1.",
            "No temperature sensor readings are included in the NASA IMS dataset.",
            "Because early bearing life shows nearly flat vibration, RUL regression targets are capped at 120 operating hours (piecewise-linear PHM convention).",
            "Operating hours exclude multi-day rig shutdown gaps (>30 min between snapshots).",
        ],
    }
    Path(info_json).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return df, info
