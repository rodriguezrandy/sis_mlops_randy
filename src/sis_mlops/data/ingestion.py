"""Ingesta escalable: proyección de columnas + pre-agregación mensual por archivo.

Cada Parquet (~100k filas) se reduce a unas pocas filas por mes antes de concatenar, así
que nunca se cargan los ~75 M de filas de Silver en memoria.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from sis_mlops.data.repository import ParquetRepository
from sis_mlops.exceptions import DataSourceError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)


def _aggregate_file(
    repo: ParquetRepository, name: str, columns: list[str], group_cols: list[str], target: str
) -> tuple[pd.DataFrame, int]:
    df = repo.read(name, columns)
    n_rows = len(df)
    for col in group_cols:
        df[col] = df[col].astype("string").str.strip()
    df[target] = pd.to_numeric(df[target], errors="coerce")
    df["_n_rows"] = 1
    df["_n_invalid_target"] = df[target].isna().astype(int)
    agg = (
        df.groupby(group_cols, dropna=False, observed=True)
        .agg(
            **{
                target: (target, "sum"),
                "n_registros": ("_n_rows", "sum"),
                "n_objetivo_invalido": ("_n_invalid_target", "sum"),
            }
        )
        .reset_index()
    )
    return agg, n_rows


def ingest(repo: ParquetRepository, config: AppConfig) -> pd.DataFrame:
    """Lee todos los Parquet de la fuente y devuelve el agregado mensual."""
    files = repo.list_files()
    if not files:
        raise DataSourceError(f"No se encontraron archivos Parquet en {repo.description}")
    columns, group_cols = config.data.read_columns, config.data.group_columns
    target = config.data.target
    logger.info("Ingesta desde %s: %d archivos, columnas=%s", repo.description, len(files), columns)

    parts: list[pd.DataFrame] = []
    total_rows = 0
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, config.data.max_workers)) as pool:
        futures = {
            pool.submit(_aggregate_file, repo, f, columns, group_cols, target): f for f in files
        }
        for i, future in enumerate(as_completed(futures), start=1):
            name = futures[future]
            try:
                agg, n_rows = future.result()
                agg["_archivo"] = name
                parts.append(agg)
                total_rows += n_rows
            except Exception as exc:
                errors.append(f"{name}: {exc}")
                logger.error("Error leyendo %s: %s", name, exc)
            if i % 50 == 0 or i == len(files):
                logger.info("  %d/%d archivos procesados (%s filas)", i, len(files), f"{total_rows:,}")

    if not parts:
        raise DataSourceError(f"No se pudo leer ningún archivo. Errores: {errors[:3]}")
    if errors:
        logger.warning("%d archivos con error fueron omitidos", len(errors))

    combined = pd.concat(parts, ignore_index=True)
    result = (
        combined.groupby(group_cols, dropna=False, observed=True)
        .agg(
            **{
                target: (target, "sum"),
                "n_registros": ("n_registros", "sum"),
                "n_objetivo_invalido": ("n_objetivo_invalido", "sum"),
                "n_archivos": ("_archivo", "nunique"),
            }
        )
        .reset_index()
    )
    result.attrs["source_rows"] = total_rows
    result.attrs["files"] = len(files)
    logger.info(
        "Ingesta completa: %s filas fuente → %s filas agregadas", f"{total_rows:,}", f"{len(result):,}"
    )
    return result
