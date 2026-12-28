"""Unit tests for src.feature_engineering (isolated software test fixtures)."""

from __future__ import annotations

import numpy as np

from src.feature_engineering import (
    TIME_FEATURE_NAMES,
    extract_frequency_domain_features,
    extract_signal_features,
    extract_time_domain_features,
)


def test_pure_sine_wave_time_and_frequency_features():
    fs = 20000.0
    n = 20480
    t = np.arange(n) / fs
    freq = 1000.0
    amp = 2.0
    sig = amp * np.sin(2 * np.pi * freq * t)

    t_feats = extract_time_domain_features(sig)
    for name in TIME_FEATURE_NAMES:
        assert name in t_feats
        assert np.isfinite(t_feats[name])

    expected_rms = amp / np.sqrt(2.0)
    assert abs(t_feats["rms"] - expected_rms) < 0.01
    assert abs(t_feats["crest_factor"] - np.sqrt(2.0)) < 0.02
    assert abs(t_feats["mean"]) < 0.01

    f_feats = extract_frequency_domain_features(
        sig, sampling_rate_hz=fs, bands_hz=[(0, 500), (500, 1500), (1500, 10000)]
    )
    assert abs(f_feats["dominant_freq_hz"] - freq) < 5.0
    assert f_feats["band_ratio_500_1500hz"] > 0.99


def test_zero_signal_is_numerically_stable():
    sig = np.zeros(2048)
    feats = extract_signal_features(sig, sampling_rate_hz=20000.0, bands_hz=[(0, 5000), (5000, 10000)])
    for val in feats.values():
        assert np.isfinite(val)
    assert feats["rms"] == 0.0
    assert feats["crest_factor"] == 0.0
    assert feats["spectral_energy"] == 0.0


def test_signal_with_nan_handled_gracefully():
    sig = np.array([0.1, np.nan, -0.1, 0.2, -0.2, np.inf, 0.0, 0.1, -0.1, 0.0])
    feats = extract_signal_features(sig)
    assert np.isfinite(feats["rms"])
    assert feats["rms"] > 0.0
