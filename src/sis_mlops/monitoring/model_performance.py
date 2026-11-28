"""Degradación del modelo: WAPE reciente vs WAPE de referencia (holdout)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sis_mlops.training.metrics import regression_metrics


def check_degradation(
    model: Any,
    recent: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    reference_wape: float,
    tolerance: float = 0.2,
) -> dict[str, Any]:
    """Evalúa el modelo un paso adelante sobre los meses recientes."""
    if recent.empty:
        return {"evaluated": False, "degraded": False, "reason": "sin datos recientes"}
    preds = np.clip(model.predict(recent[feature_cols]), 0, None)
    metrics = regression_metrics(recent[target], preds)
    limit = reference_wape * (1 + tolerance)
    return {
        "evaluated": True,
        "degraded": bool(metrics["wape"] > limit),
        "current_metrics": metrics,
        "reference_wape": reference_wape,
        "wape_limit": limit,
        "tolerance": tolerance,
        "window": f"{recent['period'].min():%Y-%m} → {recent['period'].max():%Y-%m}",
    }
