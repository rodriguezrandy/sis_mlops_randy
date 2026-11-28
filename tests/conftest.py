"""Fixtures compartidas: configuración aislada en un directorio temporal y datos sintéticos."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sis_mlops.settings import Settings, load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Copia la configuración a un directorio temporal y lo usa como raíz del proyecto."""
    shutil.copytree(ROOT / "config", tmp_path / "config")
    monkeypatch.setenv("SIS_MLOPS_HOME", str(tmp_path))
    monkeypatch.delenv("SIS_MLOPS_CONFIG", raising=False)
    return tmp_path


@pytest.fixture()
def settings() -> Settings:
    return Settings(_env_file=None, data_source="local", mlflow_tracking_uri=None, api_key=None)


@pytest.fixture()
def config(project: Path, settings: Settings):
    cfg = load_config(project / "config" / "config.yaml", settings=settings)
    # Entrenamientos rápidos para las pruebas.
    cfg.hyperparameters["xgboost"]["params"]["n_estimators"] = 150
    cfg.hyperparameters["xgboost"]["params"]["learning_rate"] = 0.1
    cfg.optimization.n_trials = 3
    cfg.optimization.n_splits = 2
    return cfg


def make_series(n_regions: int = 3, n_months: int = 48, seed: int = 0) -> pd.DataFrame:
    """Series preprocesadas sintéticas (serie × mes) con estacionalidad y tendencia."""
    rng = np.random.default_rng(seed)
    periods = pd.date_range("2019-01-01", periods=n_months, freq="MS")
    rows = []
    for r in range(n_regions):
        for nivel, base in (("I", 1000.0), ("II", 400.0)):
            for t, p in enumerate(periods):
                y = base * (1 + r * 0.5) * (1 + 0.01 * t) * (1 + 0.1 * np.sin(2 * np.pi * p.month / 12))
                rows.append({"region": f"REGION{r}", "nivel_eess": nivel, "period": p,
                             "atenciones": float(y * rng.normal(1, 0.02))})
    df = pd.DataFrame(rows)
    df["series_id"] = df["region"] + "|" + df["nivel_eess"]
    return df[["series_id", "region", "nivel_eess", "period", "atenciones"]]


@pytest.fixture()
def series() -> pd.DataFrame:
    return make_series()
