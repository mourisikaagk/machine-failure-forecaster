"""Page 7: Reports & Exports."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from app_pages.ui_theme import load_csv_cached
from src.config_utils import resolve_path


def _download_file(label: str, rel_path: str, mime: str, file_name: str | None = None) -> None:
    p = resolve_path(rel_path)
    if p.exists():
        st.download_button(
            label=label,
            data=p.read_bytes(),
            file_name=file_name or p.name,
            mime=mime,
            use_container_width=True,
        )
    else:
        st.button(f"{label} (not generated yet)", disabled=True, use_container_width=True)


def render() -> None:
    st.title("Reports & Submission Exports")
    st.caption("Download reproducible datasets, validation reports, evaluation results, and the final PDF report.")

    st.markdown("### Download Generated Artifacts")
    c1, c2 = st.columns(2)
    with c1:
        _download_file("Download Vibration Features CSV", "data/features/vibration_features.csv", "text/csv")
        _download_file("Download Data Validation Report (JSON)", "reports/results/validation_report.json", "application/json")
        _download_file("Download Model Comparison CSV", "reports/results/model_comparison.csv", "text/csv")
        _download_file("Download Inspection Schedule CSV", "reports/results/inspection_schedule_default.csv", "text/csv")
    with c2:
        _download_file("Download Data Source Manifest (JSON)", "data/manifests/data_source_manifest.json", "application/json")
        _download_file("Download Detailed Evaluation (JSON)", "reports/results/detailed_evaluation.json", "application/json")
        _download_file("Download Capacity Trade-Off CSV", "reports/results/capacity_tradeoff.csv", "text/csv")
        _download_file("Download Final Report (PDF)", "reports/final_report.pdf", "application/pdf")

    st.markdown("### Quick Documentation Downloads")
    d1, d2, d3 = st.columns(3)
    with d1:
        _download_file("DATASET_INSPECTION.md", "reports/DATASET_INSPECTION.md", "text/markdown")
    with d2:
        _download_file("DATA_AVAILABILITY.md", "DATA_AVAILABILITY.md", "text/markdown")
    with d3:
        _download_file("MODEL_METHODOLOGY.md", "MODEL_METHODOLOGY.md", "text/markdown")

    st.markdown("### Preview: Model Comparison Results")
    comp = load_csv_cached("reports/results/model_comparison.csv")
    if comp is not None:
        st.dataframe(comp, use_container_width=True, hide_index=True)

    st.markdown("### Generated Figures Gallery")
    fig_dir = resolve_path("reports/figures")
    if fig_dir.exists():
        imgs = sorted(fig_dir.glob("*.png"))
        if imgs:
            cols = st.columns(2)
            for idx, img in enumerate(imgs):
                with cols[idx % 2]:
                    st.image(str(img), caption=img.name, use_container_width=True)
        else:
            st.info("No figures generated yet.")
