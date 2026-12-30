"""Centralized configuration for Workshop Machine Failure Forecaster."""
from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
MODELS_DIR = BASE_DIR / "models"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

# Ensure required runtime directories exist
for _d in (DATA_DIR, UPLOADS_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Database
DB_PATH = Path(os.environ.get("FORECASTER_DB", str(DATA_DIR / "forecaster.db")))

# Security / Upload limits
SECRET_KEY = os.environ.get("FORECASTER_SECRET_KEY", os.urandom(24).hex())
MAX_CONTENT_LENGTH = 25 * 1024 * 1024  # 25 MB
ALLOWED_EXTENSIONS = {"csv", "tsv", "txt"}

# Processed IMS dataset artifacts
IMS_FEATURES_PATH = DATA_DIR / "ims_features.csv"
IMS_INFO_PATH = DATA_DIR / "ims_dataset_info.json"

# Trained model artifacts
CLASSIFIER_PATH = MODELS_DIR / "failure_classifier.joblib"
RUL_MODEL_PATH = MODELS_DIR / "rul_regressor.joblib"
EVAL_RESULTS_PATH = MODELS_DIR / "evaluation_results.json"

# NASA IMS Test Rig specifications (from official IMS Readme PDF)
IMS_SAMPLING_RATE_HZ = 20000
IMS_POINTS_PER_SNAPSHOT = 20480
IMS_SHAFT_RPM = 2000.0
IMS_SHAFT_FREQ_HZ = IMS_SHAFT_RPM / 60.0  # 33.33 Hz
IMS_RADIAL_LOAD_LBS = 6000.0
IMS_BEARING_MODEL = "Rexnord ZA-2115 Double Row"

# Rexnord ZA-2115 theoretical bearing defect frequencies at 2000 RPM (Qiu et al., 2006)
IMS_FAULT_FREQS_HZ = {
    "BPFO": 236.4,  # Ball Pass Frequency Outer Race
    "BPFI": 296.9,  # Ball Pass Frequency Inner Race
    "BSF": 139.9,   # Ball Spin Frequency
    "FTF": 14.8,    # Fundamental Train Frequency
}

# Ground-truth experiment metadata from official IMS Readme PDF
IMS_EXPERIMENTS = {
    "Test1": {
        "name": "IMS Set 1",
        "dir_candidates": ["1st_test"],
        "channels": 8,
        "interval_note": "Every 10 min (first 43 files every 5 min)",
        "bearings": {
            "T1_B1": {"label": "Bearing 1 (Set 1)", "channels": (0, 1), "axes": "X & Y", "failed": False, "defect": "None (survived)"},
            "T1_B2": {"label": "Bearing 2 (Set 1)", "channels": (2, 3), "axes": "X & Y", "failed": False, "defect": "None (survived)"},
            "T1_B3": {"label": "Bearing 3 (Set 1)", "channels": (4, 5), "axes": "X & Y", "failed": True, "defect": "Inner race defect"},
            "T1_B4": {"label": "Bearing 4 (Set 1)", "channels": (6, 7), "axes": "X & Y", "failed": True, "defect": "Roller element defect"},
        },
    },
    "Test2": {
        "name": "IMS Set 2",
        "dir_candidates": ["2nd_test"],
        "channels": 4,
        "interval_note": "Every 10 min",
        "bearings": {
            "T2_B1": {"label": "Bearing 1 (Set 2)", "channels": (0,), "axes": "Single axis", "failed": True, "defect": "Outer race failure"},
            "T2_B2": {"label": "Bearing 2 (Set 2)", "channels": (1,), "axes": "Single axis", "failed": False, "defect": "None (survived)"},
            "T2_B3": {"label": "Bearing 3 (Set 2)", "channels": (2,), "axes": "Single axis", "failed": False, "defect": "None (survived)"},
            "T2_B4": {"label": "Bearing 4 (Set 2)", "channels": (3,), "axes": "Single axis", "failed": False, "defect": "None (survived)"},
        },
    },
    "Test3": {
        "name": "IMS Set 3",
        "dir_candidates": ["3rd_test", "4th_test/txt", "4th_test"],
        "channels": 4,
        "interval_note": "Every 10 min",
        "bearings": {
            "T3_B1": {"label": "Bearing 1 (Set 3)", "channels": (0,), "axes": "Single axis", "failed": False, "defect": "None (survived)"},
            "T3_B2": {"label": "Bearing 2 (Set 3)", "channels": (1,), "axes": "Single axis", "failed": False, "defect": "None (survived)"},
            "T3_B3": {"label": "Bearing 3 (Set 3)", "channels": (2,), "axes": "Single axis", "failed": True, "defect": "Outer race failure"},
            "T3_B4": {"label": "Bearing 4 (Set 3)", "channels": (3,), "axes": "Single axis", "failed": False, "defect": "None (survived)"},
        },
    },
}

# Predictive maintenance horizons & thresholds (configurable)
PREDICTION_HORIZON_HOURS = float(os.environ.get("PREDICTION_HORIZON_HOURS", "24"))
RUL_CAP_HOURS = float(os.environ.get("RUL_CAP_HOURS", "120"))
MISS_COST = 10  # Assumption: 1 missed failure costs 10 false-alarm machine-days
SUSTAINED_CONSECUTIVE = 3  # Require 3 consecutive flagged readings to reduce noise

# Health / Alert status thresholds
THRESHOLDS = {
    "prob_warning": float(os.environ.get("THR_PROB_WARNING", "0.35")),    # >= 35% failure probability
    "prob_critical": float(os.environ.get("THR_PROB_CRITICAL", "0.65")),  # >= 65% failure probability
    "rul_warning_hours": float(os.environ.get("THR_RUL_WARNING", "48")),  # <= 48 operating hours left
    "rul_critical_hours": float(os.environ.get("THR_RUL_CRITICAL", "20")), # <= 20 operating hours left
    "hi_warning": float(os.environ.get("THR_HI_WARNING", "65")),          # Health Index <= 65
    "hi_critical": float(os.environ.get("THR_HI_CRITICAL", "40")),        # Health Index <= 40
    "anomaly_z_threshold": float(os.environ.get("THR_ANOMALY_Z", "3.5")), # Robust z-score excursion
}
