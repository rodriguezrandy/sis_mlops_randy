"""Métricas de regresión para pronóstico. WAPE es la métrica principal."""

from __future__ import annotations

import numpy as np


def _arrays(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)


def mae(y_true, y_pred) -> float:
    t, p = _arrays(y_true, y_pred)
    return float(np.mean(np.abs(t - p)))


def rmse(y_true, y_pred) -> float:
    t, p = _arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((t - p) ** 2)))


def mape(y_true, y_pred) -> float:
    """MAPE en %, ignorando observaciones con valor real 0."""
    t, p = _arrays(y_true, y_pred)
    mask = t != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((t[mask] - p[mask]) / t[mask])) * 100)


def smape(y_true, y_pred) -> float:
    t, p = _arrays(y_true, y_pred)
    denom = np.abs(t) + np.abs(p)
    mask = denom != 0
    if not mask.any():
        return 0.0
    return float(np.mean(2 * np.abs(t[mask] - p[mask]) / denom[mask]) * 100)


def wape(y_true, y_pred) -> float:
    """WAPE en % = Σ|y − ŷ| / Σ|y|."""
    t, p = _arrays(y_true, y_pred)
    denom = np.sum(np.abs(t))
    if denom == 0:
        return float("nan")
    return float(np.sum(np.abs(t - p)) / denom * 100)


def r2(y_true, y_pred) -> float:
    t, p = _arrays(y_true, y_pred)
    ss_tot = np.sum((t - t.mean()) ** 2)
    if ss_tot == 0:
        return float("nan")
    return float(1 - np.sum((t - p) ** 2) / ss_tot)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mape": mape(y_true, y_pred),
        "smape": smape(y_true, y_pred),
        "wape": wape(y_true, y_pred),
        "r2": r2(y_true, y_pred),
    }
