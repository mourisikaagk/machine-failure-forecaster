# Experiment journal

## 2026-12-28: review fixes
- False alarms: episodes starting before the window now count; added alarm-time percentage.
- Random Forest tuning moved inside each held-out fold.
- Isolation Forest threshold now set from the test run's first 144 recordings. Still high false alarms.
- Predictions saved per horizon; dashboard loads the selected one.
- Causal features restart at each lifecycle segment.
- Added offline replay, human override log and new-trace upload.
- EDA figures were not regenerated (raw data unavailable). Features were not re-extracted.
