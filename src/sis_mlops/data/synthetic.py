"""Datos sintéticos con el mismo esquema de la capa Silver (21 columnas, todas string).

Permiten desarrollar y probar el pipeline completo sin acceso a MinIO. Reproducen las
particularidades reales: tildes inconsistentes, provincia/distrito vacíos, nivel 0 con
volúmenes ínfimos, estacionalidad, tendencia y la caída de 2020.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sis_mlops.logging_config import get_logger

logger = get_logger(__name__)

SILVER_COLUMNS = [
    "ano", "mes", "region", "provincia", "ubigeo_distrito", "distrito", "cod_unidad_ejecutora",
    "desc_unidad_ejecutora", "cod_ipress", "ipress", "nivel_eess", "plan_seguro",
    "cod_servicio", "desc_servicio", "sexo", "grupo_edad", "atenciones",
    "_anio_origen", "_semestre_origen", "_archivo_origen", "_archivo_interno",
]

REGIONS = [
    "AMAZONAS", "ÁNCASH", "APURÍMAC", "AREQUIPA", "AYACUCHO", "CAJAMARCA", "CALLAO", "CUSCO",
    "HUANCAVELICA", "HUÁNUCO", "ICA", "JUNÍN", "LA LIBERTAD", "LAMBAYEQUE", "LIMA", "LORETO",
    "MADRE DE DIOS", "MOQUEGUA", "PASCO", "PIURA", "PUNO", "SAN MARTÍN", "TACNA", "TUMBES",
    "UCAYALI",
]
GRUPOS_EDAD = ["00-04", "05-11", "12-17", "18-29", "30-59", "60+"]
_AGE_SHARE = np.array([0.18, 0.14, 0.10, 0.20, 0.27, 0.11])
_SEASON = np.array([0.92, 0.90, 1.02, 1.03, 1.06, 1.04, 1.01, 1.05, 1.04, 1.03, 0.99, 0.91])


def _strip_accents_variant(text: str, rng: np.random.Generator) -> str:
    """Simula tildes inconsistentes: 'ÁNCASH' → 'ANCASH' en ~30 % de las filas."""
    if rng.random() < 0.3:
        return (text.replace("Á", "A").replace("É", "E").replace("Í", "I")
                .replace("Ó", "O").replace("Ú", "U"))
    return text


def series_catalog(regions: list[str]) -> list[tuple[str, str, float]]:
    """Combinaciones región × nivel con su escala base (75 series con 25 regiones)."""
    rng = np.random.default_rng(7)
    catalog: list[tuple[str, str, float]] = []
    for i, region in enumerate(regions):
        size = float(rng.uniform(0.4, 2.5)) * (3.0 if region == "LIMA" else 1.0)
        catalog.append((region, "I", 60_000 * size))
        if i % 5 != 4:
            catalog.append((region, "II", 25_000 * size))
        if i % 5 in (0, 1, 2):
            catalog.append((region, "III", 15_000 * size))
        if i % 5 in (0, 2, 3):
            catalog.append((region, "0", 6.0))
    return catalog


def generate_silver(
    out_dir: Path,
    start_year: int = 2017,
    end_year: int = 2025,
    n_regions: int = 25,
    rows_per_file: int = 100_000,
    seed: int = 42,
    incomplete_last_month: bool = False,
) -> dict[str, int]:
    """Escribe Parquet en `out_dir/anio=YYYY/semestre=S/part-NNNN.parquet` + `_SUCCESS.json`."""
    rng = np.random.default_rng(seed)
    regions = REGIONS[:n_regions]
    catalog = series_catalog(regions)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_files = n_rows = 0
    t0 = pd.Timestamp(year=start_year, month=1, day=1)

    for year in range(start_year, end_year + 1):
        for semestre in (1, 2):
            months = range(1, 7) if semestre == 1 else range(7, 13)
            records: list[dict[str, str]] = []
            for month in months:
                t = (year - t0.year) * 12 + (month - 1)
                covid = 0.55 if (year == 2020 and 4 <= month <= 8) else (0.85 if year == 2020 else 1.0)
                partial = 0.3 if (incomplete_last_month and year == end_year and month == 12) else 1.0
                for s_idx, (region, nivel, base) in enumerate(catalog):
                    trend = 1.0 + 0.004 * t * (1 + (s_idx % 3) * 0.3)
                    noise = rng.normal(1.0, 0.04)
                    total = max(0.0, base * _SEASON[month - 1] * trend * covid * noise * partial)
                    ipress = [f"{s_idx:03d}{k}" for k in range(2)]
                    for k, cod in enumerate(ipress):
                        ipress_total = total * (0.6 if k == 0 else 0.4)
                        for sexo, sex_share in (("F", 0.57), ("M", 0.43)):
                            counts = rng.poisson(ipress_total * sex_share * _AGE_SHARE)
                            for grupo, count in zip(GRUPOS_EDAD, counts):
                                if count == 0 and rng.random() < 0.5:
                                    continue
                                records.append({
                                    "ano": str(year),
                                    "mes": f"{month:02d}",
                                    "region": _strip_accents_variant(region, rng),
                                    "provincia": "" if rng.random() < 0.02 else f"PROV {region[:4]}",
                                    "ubigeo_distrito": f"{s_idx:02d}{k:02d}01",
                                    "distrito": "" if rng.random() < 0.02 else f"DIST {cod}",
                                    "cod_unidad_ejecutora": f"{s_idx:04d}",
                                    "desc_unidad_ejecutora": f"UE {region}",
                                    "cod_ipress": cod,
                                    "ipress": f"IPRESS {cod}",
                                    "nivel_eess": nivel,
                                    "plan_seguro": "SIS GRATUITO" if rng.random() < 0.9 else "SIS PARA TODOS",
                                    "cod_servicio": "056",
                                    "desc_servicio": "CONSULTA EXTERNA",
                                    "sexo": sexo,
                                    "grupo_edad": grupo,
                                    "atenciones": str(int(count)),
                                    "_anio_origen": str(year),
                                    "_semestre_origen": str(semestre),
                                    "_archivo_origen": f"sis_{year}_s{semestre}.zip",
                                    "_archivo_interno": f"sis_{year}_s{semestre}.csv",
                                })
            if not records:
                continue
            part_dir = out_dir / f"anio={year}" / f"semestre={semestre}"
            part_dir.mkdir(parents=True, exist_ok=True)
            frame = pd.DataFrame.from_records(records, columns=SILVER_COLUMNS).astype(str)
            for p, start in enumerate(range(0, len(frame), rows_per_file)):
                chunk = frame.iloc[start : start + rows_per_file]
                chunk.to_parquet(part_dir / f"part-{p:04d}.parquet", index=False)
                n_files += 1
            (part_dir / "_SUCCESS.json").write_text(
                json.dumps({"rows": len(frame)}), encoding="utf-8"
            )
            n_rows += len(frame)
    logger.info("Datos sintéticos: %d archivos, %s filas en %s", n_files, f"{n_rows:,}", out_dir)
    return {"files": n_files, "rows": n_rows, "series": len(catalog)}
