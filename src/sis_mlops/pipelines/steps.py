"""Patrón Pipeline: etapas encadenables que reciben un PipelineContext (inyección de dependencias)."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from sis_mlops.exceptions import ModelNotFoundError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig, Settings, project_root

logger = get_logger(__name__)


# --------------------------------------------------------------------------- contexto
@dataclass
class PipelineContext:
    config: AppConfig
    settings: Settings
    root: Path = field(default_factory=project_root)
    store: dict[str, Any] = field(default_factory=dict)  # resultados entre etapas

    def path(self, value: str) -> Path:
        return self.config.path(value, self.root)

    @property
    def target(self) -> str:
        return self.config.data.target

    @property
    def models_dir(self) -> Path:
        return self.path(self.config.paths.models_dir)

    def reports(self, sub: str) -> Path:
        p = self.path(self.config.paths.reports_dir) / sub
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def experiments_dir(self) -> Path:
        p = self.path(self.config.paths.experiments_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def registry(self):
        from sis_mlops.persistence.model_registry import LocalModelRegistry

        r = self.config.registry
        return LocalModelRegistry(self.path(self.config.paths.registry_dir), r.metric, r.min_improvement)

    def load_serving_bundle(self):
        """Champion del registro; si no existe, el último modelo entrenado."""
        from sis_mlops.persistence.joblib_manager import load_bundle

        try:
            return self.registry().load_champion()
        except ModelNotFoundError:
            logger.warning("Sin champion registrado: se usa el último modelo de %s", self.models_dir)
            return load_bundle(self.models_dir)


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    logger.info("Guardado %s (%s filas)", path, f"{len(df):,}")


def _read_parquet(path: Path, hint: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}. Ejecuta antes `python main.py {hint}`.")
    return pd.read_parquet(path)


def _write_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


# --------------------------------------------------------------------------- base
class PipelineStep(ABC):
    name: str = "step"

    @abstractmethod
    def run(self, ctx: PipelineContext) -> Any: ...


class Pipeline:
    def __init__(self, steps: list[PipelineStep], name: str = "pipeline"):
        self.steps = steps
        self.name = name

    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        results: dict[str, Any] = {}
        started = time.perf_counter()
        logger.info("=== Pipeline '%s': %s ===", self.name, " → ".join(s.name for s in self.steps))
        for step in self.steps:
            t0 = time.perf_counter()
            logger.info("--- Etapa %s ---", step.name)
            results[step.name] = step.run(ctx)
            logger.info("--- %s completada en %.1fs ---", step.name, time.perf_counter() - t0)
        logger.info("=== Pipeline '%s' completo en %.1fs ===", self.name, time.perf_counter() - started)
        return results


# --------------------------------------------------------------------------- datos
class IngestStep(PipelineStep):
    name = "ingest"

    def run(self, ctx):
        from sis_mlops.data.ingestion import ingest
        from sis_mlops.data.repository import build_repository

        repo = build_repository(ctx.config, ctx.settings)
        raw = ingest(repo, ctx.config)
        _write_parquet(raw, ctx.path(ctx.config.paths.raw))
        ctx.store["raw"] = raw
        return {"rows": len(raw), "source_rows": raw.attrs.get("source_rows"),
                "files": raw.attrs.get("files"), "source": repo.description}


class ValidateStep(PipelineStep):
    name = "validate"

    def run(self, ctx):
        from sis_mlops.data.validation import validate_or_raise

        raw = ctx.store.get("raw")
        if raw is None:
            raw = _read_parquet(ctx.path(ctx.config.paths.raw), "ingest")
        report = validate_or_raise(raw, ctx.config, ctx.reports("validation") / "validation_report.json")
        return {"passed": report.passed}


class PreprocessStep(PipelineStep):
    name = "preprocess"

    def run(self, ctx):
        from sis_mlops.data.preprocessing import preprocess

        raw = ctx.store.get("raw")
        if raw is None:
            raw = _read_parquet(ctx.path(ctx.config.paths.raw), "ingest")
        series, report = preprocess(raw, ctx.config)
        _write_parquet(series, ctx.path(ctx.config.paths.interim))
        _write_json(asdict(report), ctx.reports("preprocessing") / "preprocessing_report.json")
        ctx.store["series"] = series
        return asdict(report)


class EDAStep(PipelineStep):
    name = "eda"

    def run(self, ctx):
        from sis_mlops.data.eda import run_eda
        from sis_mlops.data.preprocessing import preprocess

        raw = ctx.store.get("raw")
        if raw is None:
            raw = _read_parquet(ctx.path(ctx.config.paths.raw), "ingest")
        series = ctx.store.get("series")
        if series is None:
            interim = ctx.path(ctx.config.paths.interim)
            series = pd.read_parquet(interim) if interim.exists() else preprocess(raw, ctx.config)[0]
        summary = run_eda(raw, series, ctx.target, ctx.reports("eda"))
        return {"n_series": summary["n_series"], "n_periods": summary["n_periods"]}


class FeaturesStep(PipelineStep):
    name = "features"

    def run(self, ctx):
        from sis_mlops.features.feature_engineering import add_features, build_spec, training_frame

        series = ctx.store.get("series")
        if series is None:
            series = _read_parquet(ctx.path(ctx.config.paths.interim), "preprocess")
        spec = build_spec(series, ctx.config.features, ctx.target)
        feats = training_frame(add_features(series, ctx.config.features, spec), ctx.config.features,
                               ctx.target)
        out = ctx.path(ctx.config.paths.processed)
        _write_parquet(feats, out)
        _write_json(spec.to_dict(), out.with_name("feature_spec.json"))
        ctx.store.update(features=feats, spec=spec, series=series)
        return {"rows": len(feats), "n_features": len(spec.feature_names)}


def _load_features(ctx: PipelineContext):
    from sis_mlops.features.feature_engineering import FeatureSpec, restore_categories

    if "features" in ctx.store and "spec" in ctx.store:
        return ctx.store["features"], ctx.store["spec"]
    out = ctx.path(ctx.config.paths.processed)
    feats = _read_parquet(out, "features")
    spec_path = out.with_name("feature_spec.json")
    spec = FeatureSpec.from_dict(json.loads(spec_path.read_text(encoding="utf-8")))
    return restore_categories(feats, spec), spec


# --------------------------------------------------------------------------- modelado
class OptimizeStep(PipelineStep):
    name = "optimize"

    def __init__(self, n_trials: int | None = None):
        self.n_trials = n_trials

    def run(self, ctx):
        from sis_mlops.training.optimization import optimize, save_best_params

        feats, spec = _load_features(ctx)
        cfg = ctx.config
        # La optimización nunca ve los meses de test.
        test_start = sorted(feats["period"].unique())[-cfg.split.test_months]
        data = feats[feats["period"] < test_start]
        result = optimize(
            data, spec.feature_names, ctx.target, cfg.model.algorithm,
            cfg.algorithm_params(), cfg.search_space(),
            n_trials=self.n_trials or cfg.optimization.n_trials,
            n_splits=cfg.optimization.n_splits,
            fold_months=cfg.split.validation_months,
            early_stopping_rounds=cfg.model.early_stopping_rounds,
            timeout=cfg.optimization.timeout_seconds,
            seed=cfg.project.random_seed,
        )
        save_best_params(result, ctx.experiments_dir / "optuna_best_params.json")
        return {"best_wape": result["best_value_wape"], "best_params": result["best_params"]}


class TrainStep(PipelineStep):
    name = "train"

    def run(self, ctx):
        from sis_mlops.persistence.joblib_manager import ModelBundle, save_bundle
        from sis_mlops.training.optimization import load_best_params
        from sis_mlops.training.trainer import train_and_evaluate

        cfg = ctx.config
        feats, spec = _load_features(ctx)
        series = ctx.store.get("series")
        if series is None:
            series = _read_parquet(ctx.path(cfg.paths.interim), "preprocess")

        params = cfg.algorithm_params()
        if cfg.model.use_optimized_params:
            tuned = load_best_params(ctx.experiments_dir / "optuna_best_params.json", cfg.model.algorithm)
            if tuned:
                logger.info("Usando hiperparámetros optimizados: %s", tuned)
                params.update(tuned)

        result = train_and_evaluate(
            feats, spec.feature_names, ctx.target, cfg.model.algorithm, params,
            cfg.split.validation_months, cfg.split.test_months, cfg.model.early_stopping_rounds,
            cfg.model.retrain_on_full_history, cfg.project.random_seed,
        )
        val_start = pd.Timestamp(sorted(feats["period"].unique())[-(cfg.split.test_months
                                                                    + cfg.split.validation_months)])
        ref_rows = feats[(feats["period"] < val_start)
                         & (feats["period"] >= val_start - pd.DateOffset(months=24))]
        monitored = [c for c in cfg.monitoring.features if c in feats.columns]
        bundle = ModelBundle(
            model=result.final_model,
            spec=spec,
            features_config=cfg.features,
            algorithm=cfg.model.algorithm,
            params=result.params,
            holdout_metrics=result.holdout_metrics,
            history=series.copy(),
            reference_features=ref_rows[["period", *monitored, ctx.target]].reset_index(drop=True),
            feature_importance=result.eval_model.feature_importance(),
            split_info=result.split_info,
        )
        save_bundle(bundle, ctx.models_dir)
        preds_path = ctx.reports("evaluation") / "test_predictions.parquet"
        _write_parquet(result.test_predictions, preds_path)

        run = {"timestamp": datetime.now(timezone.utc).isoformat(), "algorithm": cfg.model.algorithm,
               "params": result.params, "holdout_metrics": result.holdout_metrics,
               "split": result.split_info}
        with (ctx.experiments_dir / "runs.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(run, default=str) + "\n")
        ctx.store.update(bundle=bundle, test_predictions=result.test_predictions)
        return {"holdout_metrics": result.holdout_metrics, **result.split_info}


class EvaluateStep(PipelineStep):
    name = "evaluate"

    def run(self, ctx):
        from sis_mlops.persistence.joblib_manager import load_bundle
        from sis_mlops.training.evaluator import evaluate

        preds = ctx.store.get("test_predictions")
        if preds is None:
            preds = _read_parquet(ctx.reports("evaluation") / "test_predictions.parquet", "train")
        bundle = ctx.store.get("bundle") or load_bundle(ctx.models_dir)
        result = evaluate(preds, ctx.target, bundle.feature_importance, ctx.reports("evaluation"))
        return {"metrics": result["metrics"],
                "improvement_vs_best_baseline_pct": result["improvement_vs_best_baseline_pct"]}


class RegisterStep(PipelineStep):
    name = "register"

    def run(self, ctx):
        from sis_mlops.persistence.joblib_manager import load_bundle

        bundle = ctx.store.get("bundle") or load_bundle(ctx.models_dir)
        entry = ctx.registry().register(bundle)
        uri = ctx.settings.mlflow_tracking_uri
        if uri:
            try:
                from sis_mlops.persistence.model_registry import MLflowModelRegistry

                reg = ctx.config.registry
                mlf = MLflowModelRegistry(uri, reg.mlflow_experiment, reg.mlflow_model_name)
                entry["mlflow_run_id"] = mlf.log(bundle, Path(entry["path"]), entry["promoted"])
            except Exception as exc:  # MLflow es opcional: no rompe el pipeline
                logger.warning("No se pudo registrar en MLflow (%s): %s", uri, exc)
        else:
            logger.info("MLFLOW_TRACKING_URI vacío: solo registro local")
        return entry


# --------------------------------------------------------------------------- inferencia y monitoreo
class PredictStep(PipelineStep):
    name = "predict"

    def __init__(self, horizon: int | None = None):
        self.horizon = horizon

    def run(self, ctx):
        from sis_mlops.inference.predictor import Forecaster

        horizon = self.horizon or ctx.config.inference.default_horizon
        bundle = ctx.load_serving_bundle()
        forecast = Forecaster(bundle).forecast(horizon)
        out = ctx.reports("predictions")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        forecast.to_csv(out / f"forecast_{stamp}.csv", index=False)
        forecast.to_csv(out / "forecast_latest.csv", index=False)
        totals = forecast.groupby("period")["prediction"].sum()
        logger.info("Pronóstico guardado en %s", out / "forecast_latest.csv")
        ctx.store["forecast"] = forecast
        return {"model_version": bundle.version, "horizon": horizon, "rows": len(forecast),
                "national_total": {p.strftime("%Y-%m"): round(float(v)) for p, v in totals.items()}}


class MonitorStep(PipelineStep):
    name = "monitor"

    def __init__(self, retrain: bool = False, refresh: bool = True):
        self.retrain = retrain
        self.refresh = refresh

    def run(self, ctx):
        from sis_mlops.monitoring.data_drift import detect_drift
        from sis_mlops.monitoring.model_performance import check_degradation

        cfg = ctx.config
        bundle = ctx.load_serving_bundle()
        if self.refresh:
            Pipeline([IngestStep(), ValidateStep(), PreprocessStep(), FeaturesStep()], "refresh").run(ctx)
        feats, _ = _load_features(ctx)

        periods = sorted(feats["period"].unique())
        window = periods[-cfg.monitoring.window_months:]
        current = feats[feats["period"].isin(window)]
        drift = detect_drift(bundle.reference_features, current, cfg.monitoring.features,
                             cfg.monitoring.psi_threshold, cfg.monitoring.ks_pvalue,
                             cfg.monitoring.drift_share_threshold)

        new_data = feats[feats["period"] > bundle.last_period]
        in_sample = new_data.empty
        recent = current if in_sample else new_data
        perf = check_degradation(bundle.model, recent, bundle.spec.feature_names, ctx.target,
                                 bundle.holdout_metrics["wape"], cfg.monitoring.degradation_tolerance)
        perf["in_sample"] = in_sample

        report: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": bundle.version,
            "model_last_period": bundle.last_period.strftime("%Y-%m"),
            "data_last_period": pd.Timestamp(periods[-1]).strftime("%Y-%m"),
            "drift": drift,
            "performance": perf,
            "retrain_recommended": bool(drift["drift_detected"] or perf.get("degraded")
                                        or not in_sample),
            "retrained": False,
        }
        if self.retrain and report["retrain_recommended"]:
            logger.warning("Se dispara el reentrenamiento automático")
            res = Pipeline([TrainStep(), EvaluateStep(), RegisterStep()], "retrain").run(ctx)
            report["retrained"] = True
            report["retrain_result"] = res["register"]
        out = ctx.reports("monitoring")
        _write_json(report, out / "monitoring_latest.json")
        _write_json(report, out / f"monitoring_{datetime.now():%Y%m%d_%H%M%S}.json")
        logger.info("Monitoreo: drift=%s, degradado=%s, reentrenar=%s",
                    drift["drift_detected"], perf.get("degraded"), report["retrain_recommended"])
        return report
