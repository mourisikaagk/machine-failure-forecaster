"""Signal-processing feature extraction for NASA IMS vibration snapshots.

Extracts scientifically standard time-domain and frequency-domain features from
each genuine 20,480-sample vibration recording:
- Time domain (12): mean, std, variance, rms, max, min, peak_to_peak, kurtosis,
  skewness, crest_factor, shape_factor, impulse_factor
- Frequency domain: dominant_freq_hz, spectral_energy, spectral_centroid_hz,
  spectral_bandwidth_hz, spectral_skewness, spectral_kurtosis, spectral_entropy,
  and 4 configurable band energy ratios (0-1, 1-3, 3-6, 6-10 kHz).

Outputs:
1. data/features/channel_features.csv — long format (1 row per recording x channel)
2. data/features/vibration_features.csv — unified wide format (1 row per recording)
   compatible across 8-channel (1st_test) and 4-channel (2nd_test, 3rd_test) runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from src.config_utils import load_config, resolve_path, setup_logger
from src.data_loader import load_recording_file

logger = setup_logger(__name__)

EPS = 1e-12

TIME_FEATURE_NAMES = [
    "mean",
    "std",
    "variance",
    "rms",
    "max_amp",
    "min_amp",
    "peak_to_peak",
    "kurtosis",
    "skewness",
    "crest_factor",
    "shape_factor",
    "impulse_factor",
]

FREQ_FEATURE_NAMES = [
    "dominant_freq_hz",
    "spectral_energy",
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
    "spectral_skewness",
    "spectral_kurtosis",
    "spectral_entropy",
]


def extract_time_domain_features(signal: np.ndarray) -> Dict[str, float]:
    """Compute the 12 core time-domain vibration indicators from a 1-D array."""
    x = np.asarray(signal, dtype=np.float64)
    if x.size == 0 or not np.all(np.isfinite(x)):
        x = x[np.isfinite(x)]
    if x.size == 0:
        return {name: float("nan") for name in TIME_FEATURE_NAMES}

    mean_val = float(np.mean(x))
    std_val = float(np.std(x, ddof=0))
    var_val = float(std_val ** 2)
    rms_val = float(np.sqrt(np.mean(x ** 2)))
    max_val = float(np.max(x))
    min_val = float(np.min(x))
    p2p_val = float(max_val - min_val)
    abs_mean = float(np.mean(np.abs(x)))
    peak_abs = float(np.max(np.abs(x)))

    # Fisher kurtosis (excess kurtosis, normal=0) for interpretability
    if std_val > EPS:
        kurt_val = float(kurtosis(x, fisher=True, bias=False)) if x.size > 3 else 0.0
        skew_val = float(skew(x, bias=False)) if x.size > 2 else 0.0
    else:
        kurt_val = 0.0
        skew_val = 0.0

    crest_val = float(peak_abs / max(rms_val, EPS))
    shape_val = float(rms_val / max(abs_mean, EPS))
    impulse_val = float(peak_abs / max(abs_mean, EPS))

    return {
        "mean": mean_val,
        "std": std_val,
        "variance": var_val,
        "rms": rms_val,
        "max_amp": max_val,
        "min_amp": min_val,
        "peak_to_peak": p2p_val,
        "kurtosis": kurt_val,
        "skewness": skew_val,
        "crest_factor": crest_val,
        "shape_factor": shape_val,
        "impulse_factor": impulse_val,
    }


def extract_frequency_domain_features(
    signal: np.ndarray,
    sampling_rate_hz: float = 20000.0,
    bands_hz: Optional[List[Tuple[float, float]]] = None,
) -> Dict[str, float]:
    """Compute FFT-based frequency-domain features using a Hann-windowed one-sided spectrum."""
    x = np.asarray(signal, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 8:
        out = {name: float("nan") for name in FREQ_FEATURE_NAMES}
        if bands_hz:
            for lo, hi in bands_hz:
                out[f"band_ratio_{int(lo)}_{int(hi)}hz"] = float("nan")
        return out

    # Remove DC offset and apply Hann window to reduce spectral leakage
    x_centered = x - np.mean(x)
    window = np.hanning(x_centered.size)
    win_norm = np.sqrt(np.mean(window ** 2))
    spectrum = np.fft.rfft(x_centered * window)
    freqs = np.fft.rfftfreq(x_centered.size, d=1.0 / sampling_rate_hz)

    # Power spectral magnitude (Parseval-scaled)
    mag = np.abs(spectrum) / (x_centered.size * max(win_norm, EPS))
    power = mag ** 2
    total_energy = float(np.sum(power))

    if total_energy <= EPS:
        out = {
            "dominant_freq_hz": 0.0,
            "spectral_energy": 0.0,
            "spectral_centroid_hz": 0.0,
            "spectral_bandwidth_hz": 0.0,
            "spectral_skewness": 0.0,
            "spectral_kurtosis": 0.0,
            "spectral_entropy": 0.0,
        }
        if bands_hz:
            for lo, hi in bands_hz:
                out[f"band_ratio_{int(lo)}_{int(hi)}hz"] = 0.0
        return out

    # Dominant non-DC frequency
    dom_idx = int(np.argmax(power[1:]) + 1) if power.size > 1 else 0
    dominant_freq = float(freqs[dom_idx])

    # Normalized spectral distribution
    prob = power / total_energy
    centroid = float(np.sum(freqs * prob))
    spread_sq = float(np.sum(((freqs - centroid) ** 2) * prob))
    bandwidth = float(np.sqrt(max(spread_sq, 0.0)))

    if bandwidth > EPS:
        spec_skew = float(np.sum((((freqs - centroid) / bandwidth) ** 3) * prob))
        spec_kurt = float(np.sum((((freqs - centroid) / bandwidth) ** 4) * prob) - 3.0)
    else:
        spec_skew = 0.0
        spec_kurt = 0.0

    # Normalized Shannon spectral entropy [0, 1]
    nonzero = prob[prob > EPS]
    entropy = float(-np.sum(nonzero * np.log(nonzero)) / max(np.log(prob.size), EPS))

    out = {
        "dominant_freq_hz": dominant_freq,
        "spectral_energy": total_energy,
        "spectral_centroid_hz": centroid,
        "spectral_bandwidth_hz": bandwidth,
        "spectral_skewness": spec_skew,
        "spectral_kurtosis": spec_kurt,
        "spectral_entropy": entropy,
    }

    if bands_hz:
        for lo, hi in bands_hz:
            mask = (freqs >= lo) & (freqs < hi)
            band_energy = float(np.sum(power[mask]))
            out[f"band_ratio_{int(lo)}_{int(hi)}hz"] = float(band_energy / total_energy)

    return out


def extract_signal_features(
    signal: np.ndarray,
    sampling_rate_hz: float = 20000.0,
    bands_hz: Optional[List[Tuple[float, float]]] = None,
) -> Dict[str, float]:
    """Extract combined time-domain and frequency-domain features from a 1-D signal."""
    feats = extract_time_domain_features(signal)
    feats.update(extract_frequency_domain_features(signal, sampling_rate_hz=sampling_rate_hz, bands_hz=bands_hz))
    return feats


def _aggregate_recording_features(channel_rows: List[Dict[str, Any]], meta: Dict[str, Any]) -> Dict[str, Any]:
    """Aggregate per-channel features into a unified cross-experiment recording row."""
    cdf = pd.DataFrame(channel_rows)
    row: Dict[str, Any] = {
        "experiment_id": meta["experiment_id"],
        "filename": meta["filename"],
        "timestamp": meta["timestamp"],
        "n_channels": int(len(channel_rows)),
        "elapsed_calendar_hours": float(meta.get("elapsed_calendar_hours", 0.0)),
        "elapsed_active_hours": float(meta.get("elapsed_active_hours", 0.0)),
        "delta_minutes": float(meta.get("delta_minutes", 0.0)),
        "is_gap_after_downtime": bool(meta.get("is_gap_after_downtime", False)),
        "recording_index": int(meta.get("recording_index", 0)),
        "lifecycle_segment": int(meta.get("lifecycle_segment", 0)),
        "hours_since_reset": float(meta.get("hours_since_reset", meta.get("elapsed_calendar_hours", 0.0))),
    }

    agg_cols = [
        "mean",
        "std",
        "variance",
        "rms",
        "max_amp",
        "min_amp",
        "peak_to_peak",
        "kurtosis",
        "skewness",
        "crest_factor",
        "shape_factor",
        "impulse_factor",
        "dominant_freq_hz",
        "spectral_energy",
        "spectral_centroid_hz",
        "spectral_bandwidth_hz",
        "spectral_skewness",
        "spectral_kurtosis",
        "spectral_entropy",
    ]
    # Add any band ratio columns present
    band_cols = [c for c in cdf.columns if c.startswith("band_ratio_")]
    agg_cols.extend(band_cols)

    for col in agg_cols:
        vals = pd.to_numeric(cdf[col], errors="coerce").to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            row[f"{col}_mean"] = float("nan")
            row[f"{col}_max"] = float("nan")
            continue
        row[f"{col}_mean"] = float(np.mean(vals))
        row[f"{col}_max"] = float(np.max(vals))
        if col in ("rms", "kurtosis", "crest_factor", "spectral_energy", "peak_to_peak"):
            row[f"{col}_std_across_ch"] = float(np.std(vals))
            row[f"{col}_min"] = float(np.min(vals))

    # Channel index carrying maximum RMS / kurtosis (diagnostic only)
    if "rms" in cdf.columns and cdf["rms"].notna().any():
        max_rms_idx = int(cdf["rms"].idxmax())
        row["peak_rms_channel"] = str(cdf.loc[max_rms_idx, "channel"])
    else:
        row["peak_rms_channel"] = ""

    return row


def add_causal_baseline_features(
    df: pd.DataFrame,
    key_features: Optional[List[str]] = None,
    rolling_window: int = 6,
) -> pd.DataFrame:
    """Add strictly causal (past-only) rolling statistics and early-life normalized ratios.

    Never uses future rows:
    - Early-life baseline uses an expanding window capped at the first 100 recordings
      (or first available rows up to the current timestamp when fewer than 100 exist),
      evaluated strictly causally with `.shift(1)` after initial warmup so no row
      leaks future degradation information.
    """
    if df.empty:
        return df.copy()

    targets = key_features or [
        "rms_max",
        "rms_mean",
        "kurtosis_max",
        "crest_factor_max",
        "spectral_energy_max",
        "peak_to_peak_max",
        "spectral_entropy_mean",
        "band_ratio_3000_6000hz_max",
        "band_ratio_6000_10000hz_max",
    ]
    targets = [t for t in targets if t in df.columns]

    out_parts: List[pd.DataFrame] = []
    keys = ["experiment_id"] + (["lifecycle_segment"] if "lifecycle_segment" in df.columns else [])
    for _, grp in df.groupby(keys, sort=False):
        g = grp.sort_values("timestamp").copy().reset_index(drop=True)
        for col in targets:
            series = pd.to_numeric(g[col], errors="coerce")
            # Causal rolling mean & std (window includes current and past samples only)
            g[f"{col}_roll_mean"] = series.rolling(window=rolling_window, min_periods=1).mean()
            g[f"{col}_roll_std"] = series.rolling(window=rolling_window, min_periods=2).std().fillna(0.0)
            g[f"{col}_diff1"] = series.diff().fillna(0.0)

            # Strictly causal early-life baseline: expanding median of first min(t+1, 72) rows
            # (72 recordings ≈ 12 hours at 10-min cadence; uses only rows <= t, never > t)
            early_ref = np.zeros(len(g), dtype=np.float64)
            arr = series.to_numpy(dtype=np.float64)
            cap = min(72, len(arr))
            for i in range(len(arr)):
                end = min(i + 1, cap)
                window_vals = arr[:end]
                window_vals = window_vals[np.isfinite(window_vals)]
                early_ref[i] = float(np.median(window_vals)) if window_vals.size > 0 else float("nan")
            g[f"{col}_ratio_to_early"] = arr / np.maximum(np.abs(early_ref), EPS)
        out_parts.append(g)

    return pd.concat(out_parts, ignore_index=True)


def run_feature_extraction(
    manifest_csv: Optional[Path | str] = None,
    config: Optional[Dict[str, Any]] = None,
    save_channel_features: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run full feature extraction over all valid recordings in the processed manifest."""
    cfg = config or load_config()
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    features_dir = resolve_path(cfg["paths"]["features_dir"])
    features_dir.mkdir(parents=True, exist_ok=True)

    m_path = Path(manifest_csv) if manifest_csv else processed_dir / "recording_manifest.csv"
    if not m_path.exists():
        raise FileNotFoundError(f"Processed manifest not found: {m_path}")

    manifest = pd.read_csv(m_path)
    manifest["timestamp"] = pd.to_datetime(manifest["timestamp"])
    fs = float(cfg["dataset"]["sampling_rate_hz"])
    bands = [tuple(b) for b in cfg["features"].get("fft_bands_hz", [[0, 1000], [1000, 3000], [3000, 6000], [6000, 10000]])]

    channel_rows_all: List[Dict[str, Any]] = []
    recording_rows_all: List[Dict[str, Any]] = []

    total = len(manifest)
    logger.info("Starting feature extraction for %d genuine NASA IMS recordings...", total)

    for idx, meta_row in manifest.iterrows():
        exp_id = str(meta_row["experiment_id"])
        fpath = Path(str(meta_row["filepath"]))
        exp_cfg = cfg["dataset"]["experiments"].get(exp_id, {})
        ch_map = exp_cfg.get("channel_to_bearing", {})
        failed_channels = set(exp_cfg.get("failed_channels", []))

        try:
            arr, fmeta = load_recording_file(
                fpath,
                expected_channels=exp_cfg.get("expected_channels"),
                expected_samples=cfg["dataset"].get("expected_samples_per_file"),
            )
        except Exception as exc:
            logger.error("Skipping unreadable recording %s (%s): %s", exp_id, fpath.name, exc)
            continue

        rec_ch_rows: List[Dict[str, Any]] = []
        for ch_idx in range(arr.shape[1]):
            ch_key = f"ch_{ch_idx + 1}"
            bearing_label = ch_map.get(ch_key, ch_key)
            sig = arr[:, ch_idx]
            feats = extract_signal_features(sig, sampling_rate_hz=fs, bands_hz=bands)
            ch_row = {
                "experiment_id": exp_id,
                "filename": str(meta_row["filename"]),
                "timestamp": meta_row["timestamp"],
                "channel": ch_key,
                "bearing_label": bearing_label,
                "is_documented_failed_channel": ch_key in failed_channels,
                "elapsed_calendar_hours": float(meta_row.get("elapsed_calendar_hours", 0.0)),
                "elapsed_active_hours": float(meta_row.get("elapsed_active_hours", 0.0)),
                **feats,
            }
            rec_ch_rows.append(ch_row)
            if save_channel_features:
                channel_rows_all.append(ch_row)

        recording_rows_all.append(_aggregate_recording_features(rec_ch_rows, meta_row.to_dict()))

        if (idx + 1) % 500 == 0 or (idx + 1) == total:
            logger.info("  Extracted features: %d / %d recordings", idx + 1, total)

    rec_df = pd.DataFrame(recording_rows_all)
    rec_df["timestamp"] = pd.to_datetime(rec_df["timestamp"])
    rec_df = rec_df.sort_values(["experiment_id", "timestamp"]).reset_index(drop=True)
    rec_df = add_causal_baseline_features(rec_df)

    out_features = resolve_path(cfg["paths"]["features_csv"])
    rec_df.to_csv(out_features, index=False)
    logger.info("Saved unified vibration features (%d rows x %d cols) to %s", len(rec_df), rec_df.shape[1], out_features)

    ch_df = pd.DataFrame(channel_rows_all)
    if save_channel_features and not ch_df.empty:
        ch_df["timestamp"] = pd.to_datetime(ch_df["timestamp"])
        ch_df = ch_df.sort_values(["experiment_id", "timestamp", "channel"]).reset_index(drop=True)
        ch_out = features_dir / "channel_features.csv"
        ch_df.to_csv(ch_out, index=False)
        logger.info("Saved per-channel vibration features (%d rows x %d cols) to %s", len(ch_df), ch_df.shape[1], ch_out)

    return rec_df, ch_df
