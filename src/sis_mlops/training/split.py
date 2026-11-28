"""Particiones temporales (nunca aleatorias)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import pandas as pd

from sis_mlops.exceptions import TrainingError


@dataclass(frozen=True)
class TemporalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def describe(self) -> dict[str, str]:
        def rng(df: pd.DataFrame) -> str:
            return f"{df['period'].min():%Y-%m} → {df['period'].max():%Y-%m} ({len(df)} filas)"

        return {"train": rng(self.train), "validation": rng(self.validation), "test": rng(self.test)}


def temporal_split(df: pd.DataFrame, validation_months: int, test_months: int) -> TemporalSplit:
    periods = pd.DatetimeIndex(sorted(df["period"].unique()))
    needed = validation_months + test_months + 6
    if len(periods) < needed:
        raise TrainingError(f"Historia insuficiente: {len(periods)} meses, se necesitan ≥ {needed}")
    test_start = periods[-test_months]
    val_start = periods[-(test_months + validation_months)]
    return TemporalSplit(
        train=df[df["period"] < val_start].reset_index(drop=True),
        validation=df[(df["period"] >= val_start) & (df["period"] < test_start)].reset_index(drop=True),
        test=df[df["period"] >= test_start].reset_index(drop=True),
    )


def expanding_window_folds(
    df: pd.DataFrame, n_splits: int, fold_months: int
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Validación cruzada de ventana expansiva: train crece, cada fold valida `fold_months`."""
    periods = pd.DatetimeIndex(sorted(df["period"].unique()))
    for i in range(n_splits, 0, -1):
        end = len(periods) - (i - 1) * fold_months
        start = end - fold_months
        if start < 12:
            continue
        val_periods = periods[start:end]
        train = df[df["period"] < val_periods[0]]
        val = df[df["period"].isin(val_periods)]
        yield train.reset_index(drop=True), val.reset_index(drop=True)
