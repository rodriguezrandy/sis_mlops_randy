"""Evaluación holdout: métricas vs baselines, métricas por serie y gráficos."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from sis_mlops.logging_config import get_logger  # noqa: E402
from sis_mlops.training.metrics import regression_metrics, wape  # noqa: E402

logger = get_logger(__name__)

MODELS = {
    "model": "prediction",
    "baseline_naive": "baseline_naive",
    "baseline_seasonal_naive": "baseline_seasonal_naive",
}


def compare_with_baselines(preds: pd.DataFrame, target: str) -> pd.DataFrame:
    rows = []
    for name, col in MODELS.items():
        sub = preds[[target, col]].dropna()
        rows.append({"model": name, **regression_metrics(sub[target], sub[col])})
        # Métricas sin el nivel 0 (unidades sin categoría, volumen ínfimo).
        real = preds[preds["nivel_eess"] != "0"][[target, col]].dropna()
        if len(real):
            m = regression_metrics(real[target], real[col])
            rows[-1].update({"wape_niveles_I_II_III": m["wape"], "mape_niveles_I_II_III": m["mape"]})
    return pd.DataFrame(rows)


def metrics_by_series(preds: pd.DataFrame, target: str) -> pd.DataFrame:
    out = []
    for sid, g in preds.groupby("series_id"):
        out.append({
            "series_id": sid,
            "region": g["region"].iloc[0],
            "nivel_eess": g["nivel_eess"].iloc[0],
            "mean_actual": float(g[target].mean()),
            "wape": wape(g[target], g["prediction"]),
            "wape_naive": wape(g[target], g["baseline_naive"]),
        })
    return pd.DataFrame(out).sort_values("wape", ascending=False)


def _plots(preds: pd.DataFrame, importance: dict[str, float], target: str, out: Path) -> list[str]:
    files = []
    agg = preds.groupby("period")[[target, "prediction", "baseline_naive"]].sum()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(agg.index, agg[target], marker="o", label="Real")
    ax.plot(agg.index, agg["prediction"], marker="o", label="XGBoost")
    ax.plot(agg.index, agg["baseline_naive"], linestyle="--", label="Naive (mes anterior)")
    ax.set_title("Test holdout: total nacional")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "holdout_total.png", dpi=120)
    plt.close(fig)
    files.append("holdout_total.png")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(preds[target], preds["prediction"], s=10, alpha=0.6)
    lim = float(max(preds[target].max(), preds["prediction"].max()))
    ax.plot([0, lim], [0, lim], color="gray", linestyle="--")
    ax.set_xlabel("Real")
    ax.set_ylabel("Predicción")
    ax.set_title("Real vs predicción (serie × mes)")
    fig.tight_layout()
    fig.savefig(out / "real_vs_prediccion.png", dpi=120)
    plt.close(fig)
    files.append("real_vs_prediccion.png")

    if importance:
        imp = pd.Series(importance).sort_values().tail(15)
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.barh(imp.index, imp.values, color="#2a9d8f")
        ax.set_title("Importancia de variables (gain)")
        fig.tight_layout()
        fig.savefig(out / "importancia_variables.png", dpi=120)
        plt.close(fig)
        files.append("importancia_variables.png")
    return files


def evaluate(
    preds: pd.DataFrame, target: str, importance: dict[str, float], out_dir: Path
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    comparison = compare_with_baselines(preds, target)
    per_series = metrics_by_series(preds, target)
    comparison.to_csv(out_dir / "metrics_comparison.csv", index=False)
    per_series.to_csv(out_dir / "metrics_by_series.csv", index=False)
    figures = _plots(preds, importance, target, out_dir)

    model_row = comparison[comparison["model"] == "model"].iloc[0]
    best_baseline = comparison[comparison["model"] != "model"]["wape"].min()
    result = {
        "metrics": {k: float(v) for k, v in model_row.items() if k != "model"},
        "comparison": comparison.to_dict(orient="records"),
        "improvement_vs_best_baseline_pct": float((best_baseline - model_row["wape"]) / best_baseline * 100),
        "figures": figures,
    }
    (out_dir / "evaluation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "Evaluación: WAPE modelo %.2f%% vs mejor baseline %.2f%% (mejora %.1f%%)",
        model_row["wape"], best_baseline, result["improvement_vs_best_baseline_pct"],
    )
    return result
