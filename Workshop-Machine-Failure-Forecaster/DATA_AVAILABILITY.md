# DATA_AVAILABILITY.md — Feature Availability Ledger & Real-Data Audit

**Project:** Workshop Machine Failure Forecaster (`ML-10 | Cybernaut`)  
**Dataset:** Genuine NASA IMS Bearing Dataset (NSF I/UCR Center for Intelligent Maintenance Systems)

## 1. Strict Real-Data Policy

This project strictly prohibits fabricating sensor readings, operating counters, maintenance resets, failure dates, or model metrics. Every datum is classified into one of four transparent categories:

| Category | Meaning | Used in ML Training? |
|---|---|---|
| **A. Original Measurements** | Unmodified NASA IMS accelerometer waveforms & filename timestamps | Yes (source of features) |
| **B. Derived Features** | Time-domain, frequency-domain, and strictly causal baseline ratios | Yes |
| **C. Derived Research Labels** | Run-to-failure horizon labels (`1h`, `3h`, `6h`) from documented endpoints | Yes (targets only, never features) |
| **D. Software Test Fixtures** | Clearly labeled synthetic data in `tests/` (e.g., `AT-01`, `AT-02`) | **NEVER** |

## 2. Feature Availability Ledger

| Project / SRS Field | Status | Category | Notes / Source |
|---|---|---|---|
| `experiment_id` / `machine_id` | **Available** | A. Original | `1st_test`, `2nd_test`, `3rd_test` (folder `4th_test/txt`) |
| `timestamp` | **Available** | A. Original | Parsed from filename `YYYY.MM.DD.HH.MM.SS` |
| `vibration` | **Available** | A. Original | PCB 353B33 ICP accelerometers, 20 kHz, 20,480 pts/file (`8 ch` in Set 1, `4 ch` in Sets 2 & 3) |
| `RMS`, `kurtosis`, `crest_factor`, etc. | **Derived** | B. Derived | 12 time-domain + 7 frequency-domain + 4 FFT band energy ratios + causal ratios |
| `label_at_risk_{1,3,6}h` | **Derived** | C. Derived Label | Countdown to documented run-to-failure endpoint; NOT NASA-provided labels |
| `censoring_flag` | **Derived** | C. Derived Metadata | `0` for complete run-to-failure runs; `1` supported for right-censored future inputs |
| `temperature` | **UNAVAILABLE** | — | Not measured in NASA IMS. Never fabricated. |
| `load` (time-varying) | **UNAVAILABLE** | — | Constant 6000 lbs radial rig spec documented in PDF readme; no time-series stream. |
| `operating_hours` (true meter) | **UNAVAILABLE** | — | Approximated only by `elapsed_calendar_hours` / `elapsed_active_hours` from run start. |
| `maintenance_event` / reset log | **UNAVAILABLE** | — | Not recorded in NASA IMS. Verified via isolated synthetic fixture **AT-01** in `tests/test_data_validator.py`. |
| `fault_date` (exact onset time) | **UNAVAILABLE** | — | Only end-of-experiment failed bearing & mode are documented in NASA Readme. |
| `inspection_durations` / `costs` | **HYPOTHETICAL** | Planning Assumption | Adjustable user inputs in `config.yaml` and Streamlit scheduler page. |

## 3. Dataset License & Attribution

Public NASA Prognostics Data Repository benchmark created by NSF I/UCR Center for Intelligent Maintenance Systems (IMS) with support from Rexnord Corp., Milwaukee, WI. Reference: Qiu, H., Lee, J., Lin, J. (2006), *Journal of Sound and Vibration*, 289, 1066–1090.
