"""Pipeline de inferencia batch (usado por el DAG de Airflow)."""

from __future__ import annotations

from typing import Any

from sis_mlops.pipelines.steps import Pipeline, PipelineContext, PredictStep


def run_inference_pipeline(ctx: PipelineContext, horizon: int | None = None) -> dict[str, Any]:
    return Pipeline([PredictStep(horizon)], "inference").run(ctx)
