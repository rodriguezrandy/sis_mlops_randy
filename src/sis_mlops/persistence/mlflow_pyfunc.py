"""Envoltorio MLflow pyfunc: permite servir el pronóstico con `mlflow models serve`."""

from __future__ import annotations

from typing import Any

import pandas as pd

try:
    import mlflow.pyfunc

    _Base: Any = mlflow.pyfunc.PythonModel
except ImportError:  # pragma: no cover - MLflow es opcional
    _Base = object


class SisForecastPyfunc(_Base):
    """Entrada: DataFrame con columna `horizon` (y opcionales `region`, `nivel_eess`)."""

    def load_context(self, context: Any) -> None:
        from pathlib import Path

        from sis_mlops.inference.predictor import Forecaster
        from sis_mlops.persistence.joblib_manager import load_bundle

        self.forecaster = Forecaster(load_bundle(Path(context.artifacts["bundle"])))

    def predict(self, context: Any, model_input: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
        horizon = int(model_input["horizon"].iloc[0]) if "horizon" in model_input else 1
        regions = model_input["region"].dropna().unique().tolist() if "region" in model_input else None
        niveles = (
            model_input["nivel_eess"].dropna().unique().tolist() if "nivel_eess" in model_input else None
        )
        return self.forecaster.forecast(horizon, regions or None, niveles or None)
