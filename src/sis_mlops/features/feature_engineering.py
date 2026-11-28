"""Ingeniería de variables sin fuga de información.

Todas las variables de la fila del mes t se calculan solo con valores hasta t − 1
(se aplica `shift(1)` antes de cualquier ventana), por lo que la misma función sirve para
entrenamiento y para el pronóstico recursivo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sis_mlops.settings import FeaturesConfig

CATEGORICAL = ["region", "nivel_eess"]
CALENDAR = ["month", "quarter", "year", "month_sin", "month_cos", "time_index"]


@dataclass(frozen=True)
class FeatureSpec:
    """Describe las variables y las categorías fijas (necesarias en inferencia)."""

    feature_names: list[str]
    categories: dict[str, list[str]]
    start_period: pd.Timestamp
    target: str = "atenciones"

    def to_dict(self) -> dict:
        return {
            "feature_names": self.feature_names,
            "categories": self.categories,
            "start_period": self.start_period.strftime("%Y-%m-%d"),
            "target": self.target,
        }

    @classmethod
    def from_dict(cls, data: dict) -> FeatureSpec:
        return cls(
            list(data["feature_names"]),
            {k: list(v) for k, v in data["categories"].items()},
            pd.Timestamp(data["start_period"]),
            data.get("target", "atenciones"),
        )


def feature_names(cfg: FeaturesConfig) -> list[str]:
    names = list(CATEGORICAL)
    names += [f"lag_{k}" for k in cfg.lags]
    names += [f"rolling_mean_{w}" for w in cfg.rolling_windows]
    names += [f"rolling_std_{w}" for w in cfg.rolling_windows]
    names += ["ewm_mean", "expanding_mean", "momentum"]
    names += CALENDAR
    return names


def build_spec(series: pd.DataFrame, cfg: FeaturesConfig, target: str = "atenciones") -> FeatureSpec:
    categories = {c: sorted(series[c].astype(str).unique().tolist()) for c in CATEGORICAL}
    return FeatureSpec(feature_names(cfg), categories, pd.Timestamp(series["period"].min()), target)


def add_features(series: pd.DataFrame, cfg: FeaturesConfig, spec: FeatureSpec) -> pd.DataFrame:
    """Añade las 22 variables a un frame `series_id, region, nivel_eess, period, target`.

    Filas con objetivo NaN (meses futuros) reciben variables calculadas con la historia previa.
    """
    target = spec.target
    df = series.sort_values(["series_id", "period"]).reset_index(drop=True).copy()
    grouped = df.groupby("series_id", sort=False, observed=True)[target]

    for k in cfg.lags:
        df[f"lag_{k}"] = grouped.shift(k)

    past = grouped.shift(1)
    past_grouped = past.groupby(df["series_id"], sort=False)
    for w in cfg.rolling_windows:
        df[f"rolling_mean_{w}"] = past_grouped.transform(lambda s, w=w: s.rolling(w, min_periods=1).mean())
        df[f"rolling_std_{w}"] = past_grouped.transform(lambda s, w=w: s.rolling(w, min_periods=2).std())
    df["ewm_mean"] = past_grouped.transform(lambda s: s.ewm(alpha=cfg.ewm_alpha, adjust=False).mean())
    df["expanding_mean"] = past_grouped.transform(lambda s: s.expanding(min_periods=1).mean())
    short = f"rolling_mean_{min(cfg.rolling_windows)}"
    df["momentum"] = df["lag_1"] - df[short]

    month = df["period"].dt.month
    df["month"] = month
    df["quarter"] = df["period"].dt.quarter
    df["year"] = df["period"].dt.year
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    df["time_index"] = (
        (df["period"].dt.year - spec.start_period.year) * 12
        + (df["period"].dt.month - spec.start_period.month)
    )
    df["history_len"] = df.groupby("series_id", sort=False).cumcount()

    for col in CATEGORICAL:
        df[col] = pd.Categorical(df[col].astype(str), categories=spec.categories[col])
    return df


def training_frame(features: pd.DataFrame, cfg: FeaturesConfig, target: str) -> pd.DataFrame:
    """Filas utilizables para entrenar: objetivo conocido y suficiente historia."""
    mask = features[target].notna() & (features["history_len"] >= cfg.min_history)
    return features.loc[mask].reset_index(drop=True)


def restore_categories(df: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    """Reaplica las categorías fijas (p. ej. tras leer Parquet)."""
    out = df.copy()
    for col in CATEGORICAL:
        out[col] = pd.Categorical(out[col].astype(str), categories=spec.categories[col])
    return out
