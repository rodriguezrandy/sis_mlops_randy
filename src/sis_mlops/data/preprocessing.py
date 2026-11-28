"""Preprocesamiento: periodo, normalización de texto, inválidos, meses vacíos y outliers.

Salida: una fila por serie (región × nivel_eess) y mes, con la columna `atenciones`.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)

_NIVEL_MAP = {"0": "0", "1": "I", "2": "II", "3": "III", "I": "I", "II": "II", "III": "III",
              "SIN CATEGORIA": "0", "SC": "0"}


def normalize_text(value: Any) -> Any:
    """Mayúsculas, sin tildes y con espacios simples: 'Áncash ' → 'ANCASH'."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
        return pd.NA
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = " ".join(text.upper().split())
    return text or pd.NA


def normalize_nivel(value: Any) -> Any:
    text = normalize_text(value)
    if text is pd.NA:
        return pd.NA
    text = text.replace("NIVEL", "").strip()
    return _NIVEL_MAP.get(text, pd.NA)


def series_id(region: pd.Series, nivel: pd.Series) -> pd.Series:
    return region.astype(str) + "|" + nivel.astype(str)


@dataclass
class PreprocessReport:
    input_rows: int = 0
    dropped_invalid: int = 0
    filled_months: int = 0
    dropped_incomplete_month: str | None = None
    clipped_values: int = 0
    n_series: int = 0
    n_periods: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def detect_incomplete_last_month(totals: pd.Series, ratio: float, lookback: int) -> bool:
    """True si el último mes tiene un total anómalamente bajo (carga parcial)."""
    if len(totals) <= lookback:
        return False
    last = float(totals.iloc[-1])
    reference = float(totals.iloc[-lookback - 1 : -1].median())
    return reference > 0 and last < ratio * reference


def clip_outliers_iqr(values: pd.Series, k: float) -> pd.Series:
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    if iqr <= 0:
        return values
    return values.clip(lower=max(0.0, q1 - k * iqr), upper=q3 + k * iqr)


def preprocess(raw: pd.DataFrame, config: AppConfig) -> tuple[pd.DataFrame, PreprocessReport]:
    target = config.data.target
    report = PreprocessReport(input_rows=len(raw))
    df = raw.copy()

    year = pd.to_numeric(df["ano"], errors="coerce")
    month = pd.to_numeric(df["mes"], errors="coerce")
    df["region"] = df["region"].map(normalize_text)
    df["nivel_eess"] = df["nivel_eess"].map(normalize_nivel)
    df[target] = pd.to_numeric(df[target], errors="coerce")

    valid = (
        year.between(1990, 2100)
        & month.between(1, 12)
        & df["region"].notna()
        & df["nivel_eess"].notna()
        & df[target].notna()
        & (df[target] >= 0)
    )
    report.dropped_invalid = int((~valid).sum())
    df = df.loc[valid].copy()
    df["period"] = pd.to_datetime(
        {"year": year[valid].astype(int), "month": month[valid].astype(int), "day": 1}
    )
    df["region"] = df["region"].astype(str)
    df["nivel_eess"] = df["nivel_eess"].astype(str)

    series = (
        df.groupby(["region", "nivel_eess", "period"], observed=True)[target].sum().reset_index()
    )

    # Último mes incompleto (carga parcial del periodo más reciente).
    totals = series.groupby("period")[target].sum().sort_index()
    if detect_incomplete_last_month(
        totals, config.preprocessing.incomplete_month_ratio, config.preprocessing.incomplete_lookback
    ):
        last = totals.index[-1]
        report.dropped_incomplete_month = last.strftime("%Y-%m")
        logger.warning("Último mes %s incompleto: se descarta", report.dropped_incomplete_month)
        series = series[series["period"] < last]

    # Completar meses vacíos con 0 (rejilla completa serie × mes).
    if config.preprocessing.fill_missing_months:
        periods = pd.date_range(series["period"].min(), series["period"].max(), freq="MS")
        keys = series[["region", "nivel_eess"]].drop_duplicates()
        grid = keys.merge(pd.DataFrame({"period": periods}), how="cross")
        before = len(series)
        series = grid.merge(series, on=["region", "nivel_eess", "period"], how="left")
        series[target] = series[target].fillna(0.0)
        report.filled_months = len(series) - before

    # Outliers por serie (IQR).
    if config.preprocessing.outliers.method == "iqr":
        original = series[target].astype(float)
        series[target] = series.groupby(["region", "nivel_eess"], observed=True)[target].transform(
            lambda s: clip_outliers_iqr(s.astype(float), config.preprocessing.outliers.k)
        )
        report.clipped_values = int((~np.isclose(original, series[target])).sum())

    series["series_id"] = series_id(series["region"], series["nivel_eess"])
    series = series.sort_values(["series_id", "period"]).reset_index(drop=True)
    series[target] = series[target].astype(float)
    report.n_series = int(series["series_id"].nunique())
    report.n_periods = int(series["period"].nunique())
    logger.info(
        "Preprocesamiento: %d series × %d meses (%d inválidos, %d meses completados, %d recortes)",
        report.n_series, report.n_periods, report.dropped_invalid, report.filled_months,
        report.clipped_values,
    )
    return series[["series_id", "region", "nivel_eess", "period", target]], report
