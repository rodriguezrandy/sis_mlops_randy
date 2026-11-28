"""Registro champion/challenger local + adapter opcional de MLflow Model Registry."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sis_mlops.exceptions import ModelNotFoundError
from sis_mlops.logging_config import get_logger
from sis_mlops.persistence.joblib_manager import BUNDLE_FILE, ModelBundle, load_bundle, save_bundle

logger = get_logger(__name__)


class LocalModelRegistry:
    """Versiona modelos en `models/registry/vN/` y mantiene un champion en registry.json.

    Un challenger solo se promueve si mejora la métrica (menor es mejor) en
    `min_improvement` relativo.
    """

    def __init__(self, root: Path, metric: str = "wape", min_improvement: float = 0.0):
        self.root = root
        self.metric = metric
        self.min_improvement = min_improvement
        self.index_path = root / "registry.json"

    # ------------------------------------------------------------------ estado
    def _load(self) -> dict[str, Any]:
        if self.index_path.exists():
            return json.loads(self.index_path.read_text(encoding="utf-8"))
        return {"champion": None, "versions": []}

    def _save(self, data: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def info(self) -> dict[str, Any]:
        return self._load()

    def champion_path(self) -> Path | None:
        champion = self._load().get("champion")
        return self.root / champion / BUNDLE_FILE if champion else None

    def load_champion(self) -> ModelBundle:
        path = self.champion_path()
        if path is None:
            raise ModelNotFoundError("No hay champion registrado. Ejecuta `python main.py register`.")
        return load_bundle(path)

    # ------------------------------------------------------------------ registro
    def register(self, bundle: ModelBundle) -> dict[str, Any]:
        data = self._load()
        version = f"v{len(data['versions']) + 1}"
        target = self.root / version
        if target.exists():
            shutil.rmtree(target)
        bundle.version = version
        save_bundle(bundle, target)
        metrics = {k: float(v) for k, v in bundle.holdout_metrics.items()}
        value = float(metrics[self.metric])

        champion = data.get("champion")
        champion_value = None
        if champion:
            champion_entry = next(v for v in data["versions"] if v["version"] == champion)
            champion_value = float(champion_entry["metrics"][self.metric])
        promote = champion_value is None or value < champion_value * (1 - self.min_improvement)

        entry = {
            "version": version,
            "registered_at": datetime.now(timezone.utc).isoformat(),
            "metrics": metrics,
            "stage": "champion" if promote else "challenger",
        }
        if promote:
            for v in data["versions"]:
                if v["stage"] == "champion":
                    v["stage"] = "archived"
            data["champion"] = version
        data["versions"].append(entry)
        self._save(data)
        logger.info(
            "Registro %s: %s=%.3f (champion previo=%s) → %s",
            version, self.metric, value,
            f"{champion_value:.3f}" if champion_value is not None else "ninguno", entry["stage"],
        )
        return {**entry, "path": str(target), "previous_champion_value": champion_value,
                "promoted": promote}


class MLflowModelRegistry:
    """Adapter de MLflow: registra parámetros, métricas y el modelo pyfunc."""

    def __init__(self, tracking_uri: str, experiment: str, model_name: str):
        import mlflow

        self.mlflow = mlflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)
        self.model_name = model_name

    def log(self, bundle: ModelBundle, model_dir: Path, promoted: bool) -> str:
        from sis_mlops.persistence.mlflow_pyfunc import SisForecastPyfunc

        mlflow = self.mlflow
        with mlflow.start_run(run_name=f"{bundle.algorithm}-{bundle.version}") as run:
            mlflow.log_params({k: v for k, v in bundle.params.items() if v is not None})
            mlflow.log_metrics({f"holdout_{k}": float(v) for k, v in bundle.holdout_metrics.items()
                                if v == v})
            mlflow.set_tags({"stage": "champion" if promoted else "challenger",
                             "local_version": bundle.version or ""})
            mlflow.log_artifact(str(model_dir / "metadata.json"))
            mlflow.pyfunc.log_model(
                "model",
                python_model=SisForecastPyfunc(),
                artifacts={"bundle": str(model_dir / BUNDLE_FILE)},
                registered_model_name=self.model_name,
            )
            logger.info("MLflow run %s registrado en '%s'", run.info.run_id, self.model_name)
            return str(run.info.run_id)
