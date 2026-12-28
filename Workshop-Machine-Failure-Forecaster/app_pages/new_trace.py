"""Score an unseen machine trace (ZIP of NASA-format snapshot files)."""
import io
import zipfile

import numpy as np
import pandas as pd
import streamlit as st

from src.config_utils import load_config, resolve_path
from src.feature_engineering import _aggregate_recording_features, add_causal_baseline_features, extract_signal_features
from src.model_manager import load_model_artifact


def render() -> None:
    st.title("New Machine Trace")
    st.warning("This machine has no failure history. Scores are unvalidated indicators, not failure probabilities.")
    up = st.file_uploader("ZIP of snapshot files named YYYY.MM.DD.HH.MM.SS (one column per channel)", type="zip")
    if up is None:
        return
    cfg = load_config()
    rows = []
    try:
        with zipfile.ZipFile(io.BytesIO(up.getvalue())) as z:
            for name in sorted(n for n in z.namelist() if not n.endswith("/")):
                base = name.split("/")[-1]
                ts = pd.to_datetime(base, format=cfg["dataset"]["timestamp_format"])
                arr = np.loadtxt(io.BytesIO(z.read(name)), ndmin=2)
                if not np.isfinite(arr).all() or len(arr) < 1024:
                    raise ValueError(f"{base}: invalid or too short")
                meta = {"experiment_id": "NEW", "filename": base, "timestamp": ts}
                ch = [{"channel": f"ch_{i + 1}", "bearing_label": f"ch_{i + 1}", **extract_signal_features(
                    arr[:, i], sampling_rate_hz=cfg["dataset"]["sampling_rate_hz"],
                    bands_hz=cfg["features"]["fft_bands_hz"])} for i in range(arr.shape[1])]
                rows.append(_aggregate_recording_features(ch, meta))
        if not rows:
            raise ValueError("The ZIP has no files")
        df = add_causal_baseline_features(pd.DataFrame(rows))
        rf, _ = load_model_artifact("random_forest_classifier", models_dir=resolve_path(cfg["paths"]["models_dir"]))
        df["risk_indicator"] = rf.predict_proba(df)
    except Exception as exc:
        st.error(f"Could not read this trace: {exc}")
        return
    if len(df) < 72:
        st.info("Fewer than 72 recordings: insufficient evidence, early-life reference still forming.")
    st.line_chart(df.set_index("timestamp")[["risk_indicator"]])
    st.line_chart(df.set_index("timestamp")[["rms_max"]])
    st.download_button("Download scores", df[["timestamp", "rms_max", "risk_indicator"]].to_csv(index=False), "new_trace_scores.csv")
