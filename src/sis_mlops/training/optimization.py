"""Optimización de hiperparámetros con Optuna (TPE + MedianPruner) y CV de ventana expansiva."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sis_mlops.logging_config import get_logger
from sis_mlops.training.metrics import wape
from sis_mlops.training.split import expanding_window_folds
from sis_mlops.training.trainer import ModelFactory

logger = get_logger(__name__)


def suggest_params(trial: Any, space: dict[str, Any]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for name, spec in space.items():
        kind = spec.get("type", "float")
        if kind == "int":
            params[name] = trial.suggest_int(name, int(spec["low"]), int(spec["high"]))
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            params[name] = trial.suggest_float(
                name, float(spec["low"]), float(spec["high"]), log=bool(spec.get("log", False))
            )
    return params


def optimize(
    data: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    algorithm: str,
    base_params: dict[str, Any],
    search_space: dict[str, Any],
    n_trials: int,
    n_splits: int,
    fold_months: int,
    early_stopping_rounds: int,
    timeout: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    import optuna

    folds = list(expanding_window_folds(data, n_splits, fold_months))
    if not folds:
        raise ValueError("No hay suficiente historia para la validación cruzada")

    def objective(trial: optuna.Trial) -> float:
        params = {**base_params, **suggest_params(trial, search_space)}
        scores, iterations = [], []
        for step, (train, val) in enumerate(folds):
            model = ModelFactory.create(algorithm, params, seed)
            model.fit(train[feature_cols], train[target], val[feature_cols], val[target],
                      early_stopping_rounds=early_stopping_rounds)
            scores.append(wape(val[target], np.clip(model.predict(val[feature_cols]), 0, None)))
            if model.best_iteration is not None:
                iterations.append(model.best_iteration)
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if iterations:
            trial.set_user_attr("best_iteration", int(np.mean(iterations)))
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
        study_name=f"sis-mlops-{algorithm}",
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)
    best = study.best_trial
    logger.info("Optuna: mejor WAPE CV %.3f%% con %s", best.value, best.params)
    return {
        "algorithm": algorithm,
        "best_value_wape": float(best.value),
        "best_params": best.params,
        "best_iteration": best.user_attrs.get("best_iteration"),
        "n_trials": len(study.trials),
        "n_folds": len(folds),
        "trials": [
            {"number": t.number, "value": t.value, "state": t.state.name, "params": t.params}
            for t in study.trials
        ],
    }


def save_best_params(result: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


def load_best_params(path: Path, algorithm: str) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return dict(data.get("best_params", {})) if data.get("algorithm") == algorithm else {}
