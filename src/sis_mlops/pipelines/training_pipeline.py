"""Pipeline de entrenamiento extremo a extremo."""

from __future__ import annotations

from typing import Any

from sis_mlops.pipelines.steps import (
    EDAStep,
    EvaluateStep,
    FeaturesStep,
    IngestStep,
    OptimizeStep,
    Pipeline,
    PipelineContext,
    PipelineStep,
    PreprocessStep,
    RegisterStep,
    TrainStep,
    ValidateStep,
)


def build_training_pipeline(
    eda: bool = False, optimize: bool = False, n_trials: int | None = None, register: bool = True
) -> Pipeline:
    steps: list[PipelineStep] = [IngestStep(), ValidateStep(), PreprocessStep()]
    if eda:
        steps.append(EDAStep())
    steps.append(FeaturesStep())
    if optimize:
        steps.append(OptimizeStep(n_trials))
    steps += [TrainStep(), EvaluateStep()]
    if register:
        steps.append(RegisterStep())
    return Pipeline(steps, "training")


def run_training_pipeline(ctx: PipelineContext, **kwargs: Any) -> dict[str, Any]:
    return build_training_pipeline(**kwargs).run(ctx)
