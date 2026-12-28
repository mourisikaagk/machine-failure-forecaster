import pandas as pd
from src.feature_engineering import add_causal_baseline_features


def test_at01_features_restart_after_reset():
    """Synthetic fixture only: history must not cross a maintenance reset."""
    df = pd.DataFrame({"experiment_id": ["SYNTH"] * 6, "timestamp": pd.date_range("2026-01-01", periods=6, freq="1h"),
                       "lifecycle_segment": [0, 0, 0, 1, 1, 1], "rms_max": [1.0, 1.0, 9.0, 2.0, 2.0, 2.0]})
    out = add_causal_baseline_features(df)
    assert out.loc[3, "rms_max_roll_mean"] == 2.0
    assert out.loc[3, "rms_max_ratio_to_early"] == 1.0
