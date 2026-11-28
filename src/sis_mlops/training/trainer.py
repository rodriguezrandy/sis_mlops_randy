"""Entrenamiento con patrón Strategy (algoritmos intercambiables) y Factory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from sis_mlops.exceptions import TrainingError
from sis_mlops.logging_config import get_logger

logger = get_logger(__name__)


class ModelStrategy(ABC):
    """Contrato común de los algoritmos de regresión."""

    name: ClassVar[str] = "base"

    def __init__(self, params: dict[str, Any] | None = None, random_state: int = 42):
        self.params = dict(params or {})
        self.random_state = random_state
        self.model: Any = None
        self.best_iteration: int | None = None
        self.feature_names: list[str] = []

    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
        early_stopping_rounds: int | None = None,
    ) -> ModelStrategy: ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...

    @abstractmethod
    def feature_importance(self) -> dict[str, float]: ...

    def final_params(self) -> dict[str, Any]:
        """Parámetros para reentrenar con todo el histórico (sin validación)."""
        return dict(self.params)

    def save_native(self, path: Path) -> Path | None:
        return None


class XGBoostStrategy(ModelStrategy):
    name = "xgboost"

    def fit(self, X, y, X_val=None, y_val=None, early_stopping_rounds=None):
        from xgboost import XGBRegressor

        self.feature_names = list(X.columns)
        params = {"random_state": self.random_state, "enable_categorical": True, "n_jobs": -1}
        params.update(self.params)
        params.setdefault("tree_method", "hist")
        use_es = X_val is not None and y_val is not None and early_stopping_rounds
        if use_es:
            params["early_stopping_rounds"] = early_stopping_rounds
            params.setdefault("eval_metric", "mae")
        self.model = XGBRegressor(**params)
        eval_set = [(X_val, y_val)] if use_es else None
        self.model.fit(X, y, eval_set=eval_set, verbose=False)
        if use_es:
            self.best_iteration = int(self.model.best_iteration)
            logger.info("XGBoost early stopping: mejor iteración %d", self.best_iteration)
        return self

    def predict(self, X):
        if self.model is None:
            raise TrainingError("Modelo no entrenado")
        if self.best_iteration is not None and getattr(self.model, "best_iteration", None) is not None:
            return self.model.predict(X[self.feature_names], iteration_range=(0, self.best_iteration + 1))
        return self.model.predict(X[self.feature_names])

    def feature_importance(self):
        booster = self.model.get_booster()
        scores = booster.get_score(importance_type="gain")
        total = sum(scores.values()) or 1.0
        return {f: float(scores.get(f, 0.0) / total) for f in self.feature_names}

    def final_params(self):
        params = dict(self.params)
        if self.best_iteration is not None:
            params["n_estimators"] = self.best_iteration + 1
        return params

    def save_native(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.get_booster().save_model(str(path))
        return path


class RandomForestStrategy(ModelStrategy):
    name = "random_forest"

    @staticmethod
    def _encode(X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col in out.columns:
            if isinstance(out[col].dtype, pd.CategoricalDtype):
                out[col] = out[col].cat.codes
        return out.fillna(-1)

    def fit(self, X, y, X_val=None, y_val=None, early_stopping_rounds=None):
        from sklearn.ensemble import RandomForestRegressor

        self.feature_names = list(X.columns)
        params = {k: v for k, v in self.params.items() if v is not None or k == "max_depth"}
        self.model = RandomForestRegressor(random_state=self.random_state, **params)
        self.model.fit(self._encode(X), y)
        return self

    def predict(self, X):
        return self.model.predict(self._encode(X[self.feature_names]))

    def feature_importance(self):
        return dict(zip(self.feature_names, map(float, self.model.feature_importances_)))


class ModelFactory:
    """Factory: crea la estrategia a partir del nombre en config.yaml."""

    _registry: ClassVar[dict[str, type[ModelStrategy]]] = {
        XGBoostStrategy.name: XGBoostStrategy,
        RandomForestStrategy.name: RandomForestStrategy,
    }

    @classmethod
    def register(cls, strategy: type[ModelStrategy]) -> None:
        cls._registry[strategy.name] = strategy

    @classmethod
    def create(cls, algorithm: str, params: dict[str, Any] | None = None, random_state: int = 42):
        if algorithm not in cls._registry:
            raise TrainingError(f"Algoritmo desconocido '{algorithm}'. Opciones: {list(cls._registry)}")
        return cls._registry[algorithm](params, random_state)

    @classmethod
    def available(cls) -> list[str]:
        return list(cls._registry)


# --------------------------------------------------------------------------- flujo completo
class TrainingResult:
    """Resultado del entrenamiento: modelo de evaluación, modelo final y holdout."""

    def __init__(
        self,
        eval_model: ModelStrategy,
        final_model: ModelStrategy,
        test_predictions: pd.DataFrame,
        holdout_metrics: dict[str, float],
        params: dict[str, Any],
        split_info: dict[str, str],
    ):
        self.eval_model = eval_model
        self.final_model = final_model
        self.test_predictions = test_predictions
        self.holdout_metrics = holdout_metrics
        self.params = params
        self.split_info = split_info


def train_and_evaluate(
    data: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    algorithm: str,
    params: dict[str, Any],
    validation_months: int,
    test_months: int,
    early_stopping_rounds: int,
    retrain_on_full_history: bool = True,
    random_state: int = 42,
) -> TrainingResult:
    """Split temporal → fit con early stopping → holdout (test) → reentrenamiento final."""
    from sis_mlops.training.metrics import regression_metrics
    from sis_mlops.training.split import temporal_split

    split = temporal_split(data, validation_months, test_months)
    logger.info("Partición temporal: %s", split.describe())

    model = ModelFactory.create(algorithm, params, random_state)
    model.fit(
        split.train[feature_cols], split.train[target],
        split.validation[feature_cols], split.validation[target],
        early_stopping_rounds=early_stopping_rounds,
    )

    test = split.test
    preds = np.clip(model.predict(test[feature_cols]), 0, None)
    test_predictions = test[["series_id", "region", "nivel_eess", "period", target]].copy()
    test_predictions["region"] = test_predictions["region"].astype(str)
    test_predictions["nivel_eess"] = test_predictions["nivel_eess"].astype(str)
    test_predictions["prediction"] = preds
    test_predictions["baseline_naive"] = test["lag_1"].to_numpy()
    test_predictions["baseline_seasonal_naive"] = test["lag_12"].to_numpy()
    metrics = regression_metrics(test[target], preds)
    logger.info("Holdout %s: WAPE=%.2f%% R2=%.4f", algorithm, metrics["wape"], metrics["r2"])

    final_params = model.final_params()
    if retrain_on_full_history:
        final = ModelFactory.create(algorithm, final_params, random_state)
        final.fit(data[feature_cols], data[target])
        logger.info("Modelo final reentrenado con todo el histórico (%d filas)", len(data))
    else:
        final = model

    info = split.describe()
    if model.best_iteration is not None:
        info["best_iteration"] = str(model.best_iteration)
    return TrainingResult(model, final, test_predictions, metrics, final_params, info)
