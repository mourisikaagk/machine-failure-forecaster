"""Model persistence, versioning, and metadata registry."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib

from src.config_utils import load_config, resolve_path, setup_logger

logger = setup_logger(__name__)


def save_model_artifact(
    model: Any,
    model_name: str,
    metadata: Dict[str, Any],
    models_dir: Optional[Path | str] = None,
    version: str = "1.0.0",
) -> Path:
    """Persist a trained model via Joblib alongside a JSON metadata sidecar."""
    cfg = load_config()
    out_dir = Path(models_dir) if models_dir else resolve_path(cfg["paths"]["models_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    artifact_path = out_dir / f"{model_name}.joblib"
    meta_path = out_dir / f"{model_name}_metadata.json"

    joblib.dump(model, artifact_path)
    full_meta = {
        "model_name": model_name,
        "version": version,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_file": artifact_path.name,
        **metadata,
    }
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(full_meta, fh, indent=2)

    logger.info("Saved model artifact %s (v%s)", artifact_path, version)
    return artifact_path


def load_model_artifact(
    model_name: str,
    models_dir: Optional[Path | str] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Load a persisted Joblib model and its JSON metadata sidecar."""
    cfg = load_config()
    in_dir = Path(models_dir) if models_dir else resolve_path(cfg["paths"]["models_dir"])
    artifact_path = in_dir / f"{model_name}.joblib"
    meta_path = in_dir / f"{model_name}_metadata.json"

    if not artifact_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")

    model = joblib.load(artifact_path)
    meta: Dict[str, Any] = {}
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
    return model, meta
