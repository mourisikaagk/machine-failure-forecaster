"""Page 6: Dataset Information & Feature Availability Ledger."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app_pages.ui_theme import get_config, load_json_cached


def render() -> None:
    st.title("Dataset Information & Provenance")
    st.caption("Complete transparency on what exists, what is derived, and what is unavailable in NASA IMS.")

    cfg = get_config()
    val_report = load_json_cached("reports/results/validation_report.json")
    manifest = load_json_cached("data/manifests/data_source_manifest.json")

    st.markdown("### Official Dataset Source")
    st.markdown(
        f"""
        - **Dataset:** {cfg['dataset']['name']}
        - **Primary URL:** {cfg['dataset']['source_url']}
        - **Alternative URL:** {cfg['dataset']['alt_url']}
        - **Documentation:** {cfg['dataset']['docs_url']}
        - **Test Rig Spec (constant metadata):** Rexnord ZA-2115 double row bearings, 2000 RPM, 6000 lbs spring radial load, PCB 353B33 Quartz ICP accelerometers, NI DAQ Card 6062E
        - **Sampling Rate:** {cfg['dataset']['sampling_rate_hz']:,} Hz | **Samples/File:** {cfg['dataset']['expected_samples_per_file']:,} (exact snapshot duration = 1.024 s)
        """
    )

    if manifest:
        st.markdown(f"**Local Raw Archive SHA-256:** `{manifest.get('raw_zip_sha256', 'N/A')}`  \n**Raw Data Modified:** `{manifest.get('raw_data_modified', False)}`")

    if val_report:
        st.markdown("### Actual Extracted Experiment Structure")
        rows = []
        for eid, s in val_report["experiments"].items():
            rows.append(
                {
                    "Experiment": eid,
                    "Actual Folder": s["folder"],
                    "Total Files": s["total_files"],
                    "Valid Files": s["valid_files"],
                    "Invalid": s["invalid_files"],
                    "Near-Zero Shutdown": s.get("shutdown_near_zero_files", 0),
                    "Channels": s["expected_channels"],
                    "Start Timestamp": s["start_timestamp"],
                    "End Timestamp": s["end_timestamp"],
                    "Gaps > 30 min": s["gap_count"],
                    "Max Gap (h)": s["max_gap_hours"],
                    "Documented Outcome": s["documented_outcome"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        if val_report.get("readme_discrepancy_note"):
            st.markdown(
                f'<div class="warn-box"><strong>Verified Archive vs Readme Discrepancy:</strong> {val_report["readme_discrepancy_note"]}</div>',
                unsafe_allow_html=True,
            )

    st.markdown("### Feature Availability Ledger (Strict Real-Data Audit)")
    ledger = pd.DataFrame(
        [
            {"Field": "machine_id / experiment_id", "Category": "A. Original (folder)", "Status": "Available", "Details": "1st_test, 2nd_test, 3rd_test (folder 4th_test/txt)"},
            {"Field": "timestamp", "Category": "A. Original (filename)", "Status": "Available", "Details": "Parsed from snapshot filename YYYY.MM.DD.HH.MM.SS"},
            {"Field": "vibration waveform", "Category": "A. Original sensor", "Status": "Available", "Details": "8 ch (1st_test), 4 ch (2nd/3rd_test), 20,480 pts/file @ 20 kHz"},
            {"Field": "RMS, kurtosis, crest, FFT features", "Category": "B. Derived features", "Status": "Derived", "Details": "12 time-domain + 7 freq-domain + 4 band ratios + causal baseline ratios"},
            {"Field": "label_at_risk_{1,3,6}h", "Category": "C. Derived research label", "Status": "Derived", "Details": "Countdown to documented experiment endpoint; NOT original NASA labels"},
            {"Field": "censoring_flag", "Category": "C. Derived metadata", "Status": "Derived", "Details": "0 for run-to-failure NASA runs; 1 reserved for right-censored inputs"},
            {"Field": "temperature", "Category": "Unavailable", "Status": "NOT in NASA IMS", "Details": "Never fabricated"},
            {"Field": "variable load", "Category": "Unavailable", "Status": "NOT in NASA IMS", "Details": "Constant 6000 lbs rig spec only; no per-timestamp sensor stream"},
            {"Field": "operating_hours counter", "Category": "Unavailable", "Status": "NOT in NASA IMS", "Details": "Approximated only by elapsed recording/calendar time from run start"},
            {"Field": "maintenance_event / resets", "Category": "Unavailable", "Status": "NOT in NASA IMS", "Details": "Verified solely via isolated synthetic fixture AT-01"},
            {"Field": "technician hours / costs", "Category": "Hypothetical input", "Status": "NOT in NASA IMS", "Details": "User-adjustable planning parameters only"},
        ]
    )
    st.dataframe(ledger, use_container_width=True, hide_index=True)

    st.markdown("### Label-Generation & Leakage Prevention Methodology")
    st.markdown(
        """
        - **Derived Run-to-Failure Labeling:** For each experiment ending at documented failure endpoint `T_end`,
          `time_to_endpoint_hours = T_end - t`. A snapshot is labeled `1` (`at-risk`) when `0 <= time_to_endpoint_hours <= H`
          for horizons `H ∈ {1, 3, 6}` hours.
        - **Shutdown Near-Zero Exclusion:** Post-run near-zero snapshots (max channel RMS < 0.01) are preserved in raw storage
          and flagged in validation reports, then excluded from modeling labels so shutdown noise never corrupts pre-failure training.
        - **Strict Leakage Prevention:** Random row splitting is forbidden. Primary evaluation uses **Leave-One-Experiment-Out (LOEO)**,
          excluding raw timestamps, IDs, elapsed countdowns, and post-failure measurements from Random Forest inputs.
        """
    )
