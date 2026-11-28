"""CLI única: `python main.py <comando>`."""

from __future__ import annotations

import json
import sys
from typing import Any

import typer

from sis_mlops.exceptions import SisMlopsError
from sis_mlops.logging_config import get_logger, setup_logging
from sis_mlops.pipelines import steps as S
from sis_mlops.settings import get_settings, load_config

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="sis-mlops · pronóstico de atenciones SIS con XGBoost")
logger = get_logger("sis_mlops.cli")


def _context(config_path: str | None = None) -> S.PipelineContext:
    settings = get_settings()
    config = load_config(config_path, settings=settings)
    setup_logging(settings.log_level, config.path(config.paths.logs_dir))
    return S.PipelineContext(config, settings)


def _run(step: S.PipelineStep, config_path: str | None = None) -> Any:
    ctx = _context(config_path)
    try:
        result = step.run(ctx)
    except (SisMlopsError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return result


ConfigOpt = typer.Option(None, "--config", "-c", help="Ruta a config.yaml")


@app.command()
def seed(
    start_year: int = typer.Option(2017, help="Primer año"),
    end_year: int = typer.Option(2025, help="Último año"),
    n_regions: int = typer.Option(25, help="Número de regiones"),
    rows_per_file: int = typer.Option(100_000, help="Filas por Parquet"),
    incomplete_last_month: bool = typer.Option(False, help="Simular último mes parcial"),
    config: str | None = ConfigOpt,
) -> None:
    """Genera datos sintéticos con el esquema Silver (para trabajar sin MinIO)."""
    from sis_mlops.data.synthetic import generate_silver

    ctx = _context(config)
    out = ctx.path(ctx.config.data.local_silver_dir)
    info = generate_silver(out, start_year, end_year, n_regions, rows_per_file,
                           ctx.config.project.random_seed, incomplete_last_month)
    typer.echo(json.dumps({"output": str(out), **info}, indent=2))


@app.command()
def ingest(config: str | None = ConfigOpt) -> None:
    """Lee Silver (MinIO o local) con proyección de columnas y pre-agregación mensual."""
    _run(S.IngestStep(), config)


@app.command()
def validate(config: str | None = ConfigOpt) -> None:
    """Valida la calidad del agregado y genera el reporte JSON."""
    _run(S.ValidateStep(), config)


@app.command()
def eda(config: str | None = ConfigOpt) -> None:
    """Análisis exploratorio: resumen JSON, reporte Markdown y gráficos."""
    _run(S.EDAStep(), config)


@app.command()
def preprocess(config: str | None = ConfigOpt) -> None:
    """Normaliza, completa meses y recorta outliers → series región × nivel."""
    _run(S.PreprocessStep(), config)


@app.command()
def features(config: str | None = ConfigOpt) -> None:
    """Genera las 22 variables sin fuga de información."""
    _run(S.FeaturesStep(), config)


@app.command()
def optimize(n_trials: int = typer.Option(None, help="Número de pruebas de Optuna"),
             config: str | None = ConfigOpt) -> None:
    """Optimiza hiperparámetros con Optuna y CV de ventana expansiva."""
    _run(S.OptimizeStep(n_trials), config)


@app.command()
def train(config: str | None = ConfigOpt) -> None:
    """Entrena (split temporal + early stopping) y reentrena con todo el histórico."""
    _run(S.TrainStep(), config)


@app.command()
def evaluate(config: str | None = ConfigOpt) -> None:
    """Métricas holdout vs baselines, métricas por serie y gráficos."""
    _run(S.EvaluateStep(), config)


@app.command()
def register(config: str | None = ConfigOpt) -> None:
    """Registra el modelo; lo promueve a champion solo si mejora el WAPE."""
    _run(S.RegisterStep(), config)


@app.command()
def predict(horizon: int = typer.Option(None, "--horizon", "-h", help="Meses a pronosticar"),
            config: str | None = ConfigOpt) -> None:
    """Pronóstico recursivo multi-mes con el champion."""
    _run(S.PredictStep(horizon), config)


@app.command()
def monitor(retrain: bool = typer.Option(False, "--retrain", help="Reentrenar si hay drift/degradación"),
            no_refresh: bool = typer.Option(False, "--no-refresh", help="No releer la fuente"),
            config: str | None = ConfigOpt) -> None:
    """Drift (PSI + KS) y degradación del modelo."""
    _run(S.MonitorStep(retrain, refresh=not no_refresh), config)


@app.command()
def pipeline(
    eda: bool = typer.Option(False, "--eda", help="Incluir EDA"),
    optimize: bool = typer.Option(False, "--optimize", help="Incluir Optuna"),
    n_trials: int = typer.Option(None, help="Pruebas de Optuna"),
    no_register: bool = typer.Option(False, "--no-register", help="No registrar el modelo"),
    config: str | None = ConfigOpt,
) -> None:
    """Pipeline completo: ingest → validate → preprocess → [eda] → features → [optimize] →
    train → evaluate → register."""
    from sis_mlops.pipelines.training_pipeline import build_training_pipeline

    ctx = _context(config)
    try:
        results = build_training_pipeline(eda, optimize, n_trials, not no_register).run(ctx)
    except (SisMlopsError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        raise typer.Exit(code=1) from exc
    summary = {k: v for k, v in results.items() if k in ("ingest", "evaluate", "register")}
    typer.echo(json.dumps(summary, indent=2, ensure_ascii=False, default=str))


@app.command()
def serve(host: str = typer.Option(None, help="Host"), port: int = typer.Option(None, help="Puerto"),
          reload: bool = typer.Option(False, help="Recarga automática (desarrollo)")) -> None:
    """Levanta la API FastAPI."""
    import uvicorn

    settings = get_settings()
    config = load_config(settings=settings)
    setup_logging(settings.log_level, config.path(config.paths.logs_dir))
    uvicorn.run("sis_mlops.api.main:app", host=host or settings.api_host,
                port=port or settings.api_port, reload=reload, factory=False)


def main() -> None:  # pragma: no cover
    try:
        app()
    except KeyboardInterrupt:
        sys.exit(130)
