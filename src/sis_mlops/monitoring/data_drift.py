"""Drift de datos: Population Stability Index (PSI) y Kolmogorov-Smirnov."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-6) -> float:
    """PSI con cortes por cuantiles de la referencia. <0,1 estable · 0,1–0,2 leve · >0,2 drift."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(ref, edges)[0] / len(ref) + eps
    cur_pct = np.histogram(cur, edges)[0] / len(cur) + eps
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def detect_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
    psi_threshold: float = 0.2,
    ks_pvalue: float = 0.05,
    share_threshold: float = 0.3,
) -> dict[str, Any]:
    by_feature: dict[str, Any] = {}
    for f in features:
        if f not in reference or f not in current:
            continue
        ref = reference[f].dropna().to_numpy(dtype=float)
        cur = current[f].dropna().to_numpy(dtype=float)
        if len(ref) < 2 or len(cur) < 2:
            continue
        p = psi(ref, cur)
        ks = stats.ks_2samp(ref, cur)
        drifted = bool(p > psi_threshold and ks.pvalue < ks_pvalue)
        by_feature[f] = {
            "psi": round(p, 4),
            "ks_statistic": round(float(ks.statistic), 4),
            "ks_pvalue": float(ks.pvalue),
            "drift": drifted,
        }
    n_drift = sum(v["drift"] for v in by_feature.values())
    share = n_drift / len(by_feature) if by_feature else 0.0
    return {
        "drift_detected": bool(share >= share_threshold and n_drift > 0),
        "drift_share": round(share, 4),
        "n_features": len(by_feature),
        "n_drifted": n_drift,
        "features": by_feature,
        "thresholds": {"psi": psi_threshold, "ks_pvalue": ks_pvalue, "share": share_threshold},
    }
