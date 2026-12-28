"""Generate the four reproducible Jupyter notebooks in notebooks/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def _md(text: str) -> Dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.splitlines()]}


def _code(text: str) -> Dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.splitlines()],
    }


def _save_nb(path: Path, cells: List[Dict[str, Any]]) -> None:
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, indent=2), encoding="utf-8")


def main() -> None:
    nb_dir = Path("notebooks")

    _save_nb(
        nb_dir / "01_data_exploration.ipynb",
        [
            _md("# 01 — NASA IMS Bearing Dataset Exploration\n**Project:** Workshop Machine Failure Forecaster (ML-10 | Cybernaut)\n\nExplores the validated NASA IMS dataset manifest, timestamp gaps, recording distributions, and genuine vibration feature trends."),
            _code("import json\nimport pandas as pd\nimport matplotlib.pyplot as plt\n\nwith open('../reports/results/validation_report.json') as f:\n    val = json.load(f)\nprint('Total files:', val['total_files'], '| Valid:', val['total_valid_files'], '| Invalid:', val['total_invalid_files'])\nfor eid, s in val['experiments'].items():\n    print(eid, '->', s['folder'], '| files:', s['total_files'], '| ch:', s['expected_channels'], '| gaps>30m:', s['gap_count'], '| shutdown-like:', s.get('shutdown_near_zero_files', 0))"),
            _code("feat_df = pd.read_csv('../data/features/vibration_features.csv')\nfeat_df['timestamp'] = pd.to_datetime(feat_df['timestamp'])\nfeat_df.groupby('experiment_id')[['rms_max', 'kurtosis_max', 'crest_factor_max', 'spectral_energy_max']].describe().round(4)"),
            _code("active = feat_df[~feat_df['is_shutdown_like']] if 'is_shutdown_like' in feat_df.columns else feat_df\nfig, axes = plt.subplots(3, 1, figsize=(12, 8))\nfor ax, eid in zip(axes, sorted(active['experiment_id'].unique())):\n    g = active[active['experiment_id'] == eid]\n    ax.plot(g['elapsed_calendar_hours'], g['rms_max'], lw=1.0)\n    ax.set_title(f'{eid} — Max RMS Vibration Over Time')\n    ax.set_ylabel('RMS')\naxes[-1].set_xlabel('Elapsed Calendar Hours')\nplt.tight_layout()\nplt.show()"),
        ],
    )

    _save_nb(
        nb_dir / "02_feature_engineering.ipynb",
        [
            _md("# 02 — Vibration Signal Feature Engineering\nDocuments the 12 time-domain, 7 frequency-domain, 4 band-energy ratio, and strictly causal early-life ratio features extracted from genuine 20 kHz snapshots."),
            _code("import sys\nsys.path.insert(0, '..')\nimport pandas as pd\nfrom src.feature_engineering import TIME_FEATURE_NAMES, FREQ_FEATURE_NAMES\nprint('Time-domain features (12):', TIME_FEATURE_NAMES)\nprint('Frequency-domain features (7):', FREQ_FEATURE_NAMES)"),
            _code("ch_df = pd.read_csv('../data/features/channel_features.csv')\nprint('Per-channel feature shape:', ch_df.shape)\nch_df.head()"),
            _code("feat_df = pd.read_csv('../data/features/vibration_features.csv')\nprint('Unified cross-experiment feature shape:', feat_df.shape)\nprint('Null count:', int(feat_df.select_dtypes('number').isna().sum().sum()))\nfeat_df.head()"),
        ],
    )

    _save_nb(
        nb_dir / "03_model_training.ipynb",
        [
            _md("# 03 — Failure Labeling & Model Training (LOEO)\nDemonstrates derived run-to-failure horizon labeling (`1h`, `3h`, `6h`), leakage-free feature selection, Usage-Age Baseline, Random Forest Classifier, and Isolation Forest training."),
            _code("import sys\nsys.path.insert(0, '..')\nimport pandas as pd\nfrom src.classification_model import select_compact_features, FailureRiskRandomForest\nfrom src.baseline_model import UsageAgeBaseline\nfrom src.anomaly_detection import VibrationAnomalyDetector\n\nlabeled = pd.read_csv('../data/features/labeled_features.csv')\nprint(pd.read_csv('../reports/results/label_distribution.csv'))"),
            _code("feature_cols = select_compact_features(labeled, max_features=24)\nprint('Leak-free sensor features selected:', len(feature_cols))\nprint(feature_cols)"),
            _code("tuning = pd.read_csv('../reports/results/rf_tuning_history.csv')\ntuning.sort_values('val_pr_auc', ascending=False).head(10)"),
        ],
    )

    _save_nb(
        nb_dir / "04_model_evaluation.ipynb",
        [
            _md("# 04 — Evaluation, Uncertainty & Explainability\nReviews Leave-One-Experiment-Out (LOEO) metrics, false alarms per day, warning lead time, calibration reliability, permutation importance, and capacity trade-offs."),
            _code("import json\nimport pandas as pd\ncomp = pd.read_csv('../reports/results/model_comparison.csv')\ncomp"),
            _code("with open('../reports/results/detailed_evaluation.json') as f:\n    detail = json.load(f)\nprint('Generalization limitation:', detail['generalization_limitation'])\nprint('Default schedule summary:', detail['default_schedule_summary'])"),
            _code("pd.read_csv('../reports/results/permutation_importance.csv').head(12)"),
            _code("pd.read_csv('../reports/results/capacity_tradeoff.csv')"),
        ],
    )
    print("Generated 4 valid notebooks in notebooks/")


if __name__ == "__main__":
    main()
