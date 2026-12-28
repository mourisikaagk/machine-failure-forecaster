# Workshop Machine Failure Forecaster (`ML-10 | Cybernaut`)

**Advanced Machine Learning — Predictive Maintenance & Uncertainty**  
Built strictly on the **genuine NASA IMS Bearing Dataset** (zero fabricated sensor readings or fake model metrics).

> **Decision-Support Disclaimer:** This application supports maintenance prioritization and early-warning review. It does **not** guarantee failure prevention and must **never** be used to automatically shut down or control industrial machinery.

## Key Highlights

- **Genuine NASA IMS Pipeline:** Read-only ingestion & full validation of all **9,464** ASCII vibration snapshots (`1st_test`: 2,156 × 8 ch; `2nd_test`: 984 × 4 ch; `3rd_test` in `4th_test/txt`: 6,324 × 4 ch — catching the real discrepancy vs NASA's Readme count of 4,448!).
- **Data Integrity & Feature Availability Ledger:** Explicitly separates original measurements, derived features, derived research labels, and isolated software test fixtures (`AT-01`, `AT-02`, `AT-03`).
- **Leakage-Free Signal Processing:** 12 time-domain features, 7 FFT frequency-domain features, 4 band-energy ratios, and strictly causal early-life baseline ratios.
- **Three Compared Models:**
  - **Model A:** Usage-Age Baseline (elapsed-time reference benchmark)
  - **Model B:** Random Forest Classifier (balanced, inner-LOEO tuned, permutation importance)
  - **Model C:** Isolation Forest Anomaly Detector (early-life healthy baseline)
- **Strict Validation:** Leave-One-Experiment-Out (LOEO) + Chronological 70/30 reference, reporting event-level recall, false alarms/day, warning lead time, PR-AUC, ROC-AUC, and probability calibration.
- **Uncertainty-Aware Alert Engine & Capacity Scheduler:** Dynamic technician-hour allocation with missed-event trade-off analysis and human inspection override.
- **Industrial Streamlit Dashboard:** 7 modular dark-navy/cyan interactive pages.
- **Verified Testing & Reporting:** 22 passing Pytest checks (including mandatory AT-01, AT-02, AT-03) and an evidence-based PDF final report (`reports/final_report.pdf`).

## Windows Setup & Execution

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Troubleshooting Common Windows Issues
- **PowerShell script execution policy error on Activate.ps1:** Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` and retry activation.
- **Missing `streamlit` command:** Run `python -m streamlit run app.py`.
- **Large raw extraction:** Keep `IMS.zip` inside `data/raw/IMS.zip`; extracted folders live under `data/raw/extracted/IMS/`.

### Reproduce the Full Pipeline

```powershell
# 1. Validate all 9,464 NASA IMS recordings & extract features
python run_ingestion_and_features.py

# 2. Generate EDA figures, derived labels, train/evaluate models, alerts & scheduler
python run_eda_and_modeling.py

# 3. Run unit & mandatory acceptance tests (AT-01, AT-02, AT-03)
pytest -v

# 4. Generate final PDF technical report
python generate_final_report.py

# 5. Launch the interactive Streamlit dashboard
streamlit run app.py
```

## Project Structure

```text
Workshop-Machine-Failure-Forecaster/
├── app.py
├── config.yaml
├── requirements.txt
├── README.md
├── DATA_AVAILABILITY.md
├── MODEL_METHODOLOGY.md
├── data/               (raw/, processed/, features/, manifests/)
├── notebooks/          (01..04 reproducible notebooks)
├── src/                (modular ML, validation, alert & scheduling engine)
├── models/             (saved Joblib artifacts + JSON metadata sidecars)
├── app_pages/          (7 Streamlit dashboard pages)
├── reports/            (figures/, results/, DATASET_INSPECTION.md, final_report.pdf)
├── tests/              (6 pytest suites incl. AT-01, AT-02, AT-03)
└── logs/
```
