# MODEL_METHODOLOGY.md — Predictive Maintenance Modeling & Validation

**Project:** Workshop Machine Failure Forecaster (`ML-10 | Cybernaut`)

## 1. Signal Feature Extraction

Each genuine snapshot contains `20,480` samples at `20,000 Hz` (`1.024 s` exact duration, though NASA's Readme describes them as 1-second snapshots).

- **Time-Domain Features (12):** Mean, Standard Deviation, Variance, RMS, Max Amplitude, Min Amplitude, Peak-to-Peak, Excess Kurtosis (Fisher), Skewness, Crest Factor, Shape Factor, Impulse Factor.
- **Frequency-Domain Features (Hann-windowed one-sided FFT):** Dominant non-DC frequency, Spectral Energy, Spectral Centroid, Spectral Bandwidth, Spectral Skewness, Spectral Kurtosis, Normalized Shannon Spectral Entropy, plus 4 band energy ratios (`0–1 kHz`, `1–3 kHz`, `3–6 kHz`, `6–10 kHz`).
- **Cross-Experiment Schema Alignment:** Because `1st_test` records 8 channels (2 axes × 4 bearings) while `2nd_test` and `3rd_test` record 4 channels (1 axis × 4 bearings), `vibration_features.csv` aggregates across channels (`max`, `mean`, `min`, `std_across_ch`) to guarantee identical input dimensions across all experiments.
- **Causal Baseline Ratios:** Rolling means/stds, first differences, and ratios relative to an expanding early-life median (capped at first 72 recordings ≈ 12 hours, using rows `<= t` strictly — zero future peeking).

## 2. Derived Failure Labeling

NASA IMS does not provide per-snapshot failure labels. We derive transparent run-to-failure horizon labels:
- `time_to_endpoint_hours = T_end - timestamp` (after flagging near-zero post-shutdown recordings with `max_rms < 0.01`)
- `label_at_risk_Hh = 1` if `0 <= time_to_endpoint_hours <= H` (with `H ∈ {1, 3, 6}` hours), else `0`
- Post-failure rows (`time_to_endpoint_hours < 0`) and right-censored runs (`censoring_flag = 1`) are strictly excluded from supervised training/negative labels.

## 3. Three Compared Approaches

1. **Model A — Usage-Age Baseline (`src/baseline_model.py`):** Smooth logistic ramp over `elapsed_active_hours` centered relative to training run durations. Serves as a transparent elapsed-time reference benchmark; NOT a sensor-based condition predictor.
2. **Model B — Random Forest Classifier (`src/classification_model.py`):** `RandomForestClassifier` with `SimpleImputer(strategy="median")`, `class_weight="balanced_subsample"`, inner-LOEO PR-AUC hyperparameter selection, and Gini + held-out Permutation Importance. Never receives timestamps, IDs, elapsed hours, or countdown labels.
3. **Model C — Isolation Forest Anomaly Detection (`src/anomaly_detection.py`):** Trained solely on the early healthy prefix (first 25%) of training experiments using `RobustScaler`. Outputs normalized deviation scores in `[0, 1]` calibrated against the 97th percentile of healthy scores. Anomaly scores are **NOT** calibrated failure probabilities.

## 4. Validation Strategy & Leakage Prevention

- **Primary Protocol:** **Leave-One-Experiment-Out (LOEO)** — train on 2 complete experiments, evaluate strictly on the 3rd unseen experiment. Random row splitting is intentionally prohibited because adjacent 10-minute snapshots are strongly autocorrelated.
- **Reference Protocol:** Chronological 70/30 within-experiment split (reported alongside LOEO for contrast).
- **Metrics:** Confusion matrix, Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Brier Score (RF only), Event-Level Recall, False Alarms per Day (episode-merged with 30-min cooldown & raw point rate), Warning Lead Time (hours), and Reliability Calibration Curve.

## 5. Key Limitations

- **Small independent run count (`N = 3`):** Only three complete run-to-failure experiments exist. LOEO prevents leakage, but cannot prove generalisation across diverse factory fleets, variable speeds, or variable loads.
- **Unobserved operating context:** Temperature, variable load, and maintenance reset events are absent from NASA IMS.
- **Decision support only:** Outputs support human inspection prioritisation and never guarantee failure prevention.
