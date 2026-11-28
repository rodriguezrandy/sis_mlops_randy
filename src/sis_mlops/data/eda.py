"""EDA reproducible: resumen JSON, reporte Markdown y gráficos PNG."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from sis_mlops.logging_config import get_logger  # noqa: E402

logger = get_logger(__name__)


def summarize(raw: pd.DataFrame, series: pd.DataFrame, target: str) -> dict[str, Any]:
    by_year = series.groupby(series["period"].dt.year)[target].sum()
    by_nivel = series.groupby("nivel_eess")[target].sum().sort_values(ascending=False)
    by_region = series.groupby("region")[target].sum().sort_values(ascending=False)
    per_series = series.groupby("series_id")[target].mean()
    summary: dict[str, Any] = {
        "raw_rows": int(len(raw)),
        "source_rows": int(raw.attrs.get("source_rows", raw.get("n_registros", pd.Series([0])).sum())),
        "n_series": int(series["series_id"].nunique()),
        "n_regions": int(series["region"].nunique()),
        "n_periods": int(series["period"].nunique()),
        "start": series["period"].min().strftime("%Y-%m"),
        "end": series["period"].max().strftime("%Y-%m"),
        "total_atenciones": float(series[target].sum()),
        "zero_share": round(float((series[target] == 0).mean()), 4),
        "by_year": {str(k): float(v) for k, v in by_year.items()},
        "by_nivel": {str(k): float(v) for k, v in by_nivel.items()},
        "top_regions": {str(k): float(v) for k, v in by_region.head(10).items()},
        "series_mean": {
            "min": float(per_series.min()),
            "median": float(per_series.median()),
            "max": float(per_series.max()),
        },
    }
    for col in ("sexo", "grupo_edad"):
        if col in raw.columns:
            values = pd.to_numeric(raw[target], errors="coerce")
            summary[f"by_{col}"] = {
                str(k): float(v) for k, v in values.groupby(raw[col].astype(str)).sum().items()
            }
    return summary


def _plots(series: pd.DataFrame, target: str, out: Path) -> list[str]:
    files: list[str] = []

    total = series.groupby("period")[target].sum()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(total.index, total.values, color="#2a6f97")
    ax.set_title("Atenciones SIS por mes (total nacional)")
    ax.set_ylabel("Atenciones")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "serie_total.png", dpi=120)
    plt.close(fig)
    files.append("serie_total.png")

    pivot = series.pivot_table(index="period", columns="nivel_eess", values=target, aggfunc="sum")
    fig, ax = plt.subplots(figsize=(11, 4))
    pivot.plot(ax=ax)
    ax.set_title("Atenciones por nivel de EESS")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "serie_por_nivel.png", dpi=120)
    plt.close(fig)
    files.append("serie_por_nivel.png")

    top = series.groupby("region")[target].sum().sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.index, top.values, color="#468faf")
    ax.set_title("Top 15 regiones por atenciones acumuladas")
    fig.tight_layout()
    fig.savefig(out / "top_regiones.png", dpi=120)
    plt.close(fig)
    files.append("top_regiones.png")

    monthly = total.to_frame("y")
    monthly["month"] = monthly.index.month
    fig, ax = plt.subplots(figsize=(9, 4))
    monthly.boxplot(column="y", by="month", ax=ax)
    ax.set_title("Estacionalidad mensual (total nacional)")
    fig.suptitle("")
    fig.tight_layout()
    fig.savefig(out / "estacionalidad.png", dpi=120)
    plt.close(fig)
    files.append("estacionalidad.png")
    return files


def run_eda(raw: pd.DataFrame, series: pd.DataFrame, target: str, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(raw, series, target)
    figures = _plots(series, target, out_dir)
    summary["figures"] = figures
    (out_dir / "eda_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# EDA · Atenciones SIS (capa Silver)",
        "",
        f"- Filas fuente: **{summary['source_rows']:,}** → agregadas: **{summary['raw_rows']:,}**",
        f"- Periodo: **{summary['start']} – {summary['end']}** ({summary['n_periods']} meses)",
        f"- Series (región × nivel): **{summary['n_series']}** en {summary['n_regions']} regiones",
        f"- Total de atenciones: **{summary['total_atenciones']:,.0f}**",
        f"- Proporción de meses en cero: {summary['zero_share']:.2%}",
        "",
        "## Atenciones por año",
        "",
        "| Año | Atenciones |",
        "|---|---|",
        *[f"| {k} | {v:,.0f} |" for k, v in summary["by_year"].items()],
        "",
        "## Atenciones por nivel",
        "",
        "| Nivel | Atenciones |",
        "|---|---|",
        *[f"| {k} | {v:,.0f} |" for k, v in summary["by_nivel"].items()],
        "",
        "## Gráficos",
        "",
        *[f"![{f}]({f})" for f in figures],
        "",
    ]
    (out_dir / "eda_report.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("EDA generado en %s", out_dir)
    return summary
