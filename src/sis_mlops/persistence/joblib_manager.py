"""Persistencia del bundle completo (Joblib) y del booster nativo (UBJSON)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from sis_mlops.exceptions import ModelNotFoundError
from sis_mlops.features.feature_engineering import FeatureSpec
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import FeaturesConfig
from sis_mlops.training.trainer import ModelStrategy

logger = get_logger(__name__)

BUNDLE_FILE = "model_bundle.joblib"
NATIVE_FILE = "model.ubj"
METADATA_FILE = "metadata.json"


@dataclass
class ModelBundle:
    """Todo lo necesario para predecir sin acceso a los datos de entrenamiento."""

    model: ModelStrategy
    spec: FeatureSpec
    features_config: FeaturesConfig
    algorithm: str
    params: dict[str, Any]
    holdout_metrics: dict[str, float]
    history: pd.DataFrame  # series preprocesadas (serie × mes)
    reference_features: pd.DataFrame  # muestra de entrenamiento para monitoreo de drift
    feature_importance: dict[str, float] = field(default_factory=dict)
    split_info: dict[str, str] = field(default_factory=dict)
    trained_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    version: str | None = None

    @property
    def last_period(self) -> pd.Timestamp:
        return pd.Timestamp(self.history["period"].max())

    def metadata(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "algorithm": self.algorithm,
            "trained_at": self.trained_at,
            "last_period": self.last_period.strftime("%Y-%m"),
            "n_series": int(self.history["series_id"].nunique()),
            "n_features": len(self.spec.feature_names),
            "feature_names": self.spec.feature_names,
            "holdout_metrics": self.holdout_metrics,
            "params": self.params,
            "split": self.split_info,
            "top_features": dict(
                sorted(self.feature_importance.items(), key=lambda kv: kv[1], reverse=True)[:10]
            ),
        }


def save_bundle(bundle: ModelBundle, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / BUNDLE_FILE
    joblib.dump(bundle, path, compress=3)
    native = bundle.model.save_native(directory / NATIVE_FILE)
    meta = bundle.metadata()
    meta["native_model"] = native.name if native else None
    (directory / METADATA_FILE).write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str),
                                           encoding="utf-8")
    logger.info("Modelo guardado en %s%s", path, f" (+ {native.name})" if native else "")
    return path


def load_bundle(path: Path) -> ModelBundle:
    path = path / BUNDLE_FILE if path.is_dir() else path
    if not path.exists():
        raise ModelNotFoundError(f"No existe el modelo {path}. Ejecuta `python main.py train`.")
    bundle = joblib.load(path)
    if not isinstance(bundle, ModelBundle):
        raise ModelNotFoundError(f"{path} no contiene un ModelBundle válido")
    return bundle
