"""Configuración tipada: comportamiento en YAML versionado y secretos en .env (Pydantic)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from sis_mlops.exceptions import ConfigurationError


def project_root() -> Path:
    """Raíz del proyecto: SIS_MLOPS_HOME o el directorio actual."""
    return Path(os.environ.get("SIS_MLOPS_HOME", Path.cwd())).resolve()


# --------------------------------------------------------------------------- secretos (.env)
class Settings(BaseSettings):
    """Variables de entorno y secretos. Nunca se escriben en el código ni en YAML."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    data_source: Literal["minio", "local"] | None = None
    minio_endpoint: str = "localhost:9000"
    minio_access_key: SecretStr | None = None
    minio_secret_key: SecretStr | None = None
    minio_secure: bool = False
    minio_bucket: str | None = None

    mlflow_tracking_uri: str | None = None

    api_host: str = "0.0.0.0"
    api_port: int = 8010
    api_key: SecretStr | None = None

    log_level: str = "INFO"


# --------------------------------------------------------------------------- YAML
class ProjectConfig(BaseModel):
    name: str = "sis-mlops"
    random_seed: int = 42


class DataConfig(BaseModel):
    source: Literal["minio", "local"] = "local"
    bucket: str = "analitica-datos"
    prefix: str = "silver/sis/"
    local_silver_dir: str = "datasets/synthetic/silver/sis"
    file_suffix: str = ".parquet"
    ignore_patterns: list[str] = Field(default_factory=lambda: ["_SUCCESS", "_delta_log"])
    max_workers: int = 8
    read_columns: list[str]
    group_columns: list[str]
    target: str = "atenciones"
    series_keys: list[str] = Field(default_factory=lambda: ["region", "nivel_eess"])
    valid_niveles: list[str] = Field(default_factory=lambda: ["0", "I", "II", "III"])


class PathsConfig(BaseModel):
    raw: str
    interim: str
    processed: str
    models_dir: str = "models"
    registry_dir: str = "models/registry"
    reports_dir: str = "reports"
    experiments_dir: str = "experiments"
    logs_dir: str = "logs"


class ValidationConfig(BaseModel):
    max_null_ratio: float = 0.05
    min_periods: int = 24
    fail_on_error: bool = True


class OutlierConfig(BaseModel):
    method: Literal["iqr", "none"] = "iqr"
    k: float = 3.0


class PreprocessingConfig(BaseModel):
    fill_missing_months: bool = True
    incomplete_month_ratio: float = 0.6
    incomplete_lookback: int = 6
    outliers: OutlierConfig = Field(default_factory=OutlierConfig)


class FeaturesConfig(BaseModel):
    lags: list[int] = Field(default_factory=lambda: [1, 2, 3, 6, 12])
    rolling_windows: list[int] = Field(default_factory=lambda: [3, 6, 12])
    ewm_alpha: float = 0.3
    min_history: int = 12


class SplitConfig(BaseModel):
    validation_months: int = 6
    test_months: int = 6


class ModelConfig(BaseModel):
    algorithm: str = "xgboost"
    use_optimized_params: bool = True
    early_stopping_rounds: int = 50
    retrain_on_full_history: bool = True


class OptimizationConfig(BaseModel):
    n_trials: int = 30
    n_splits: int = 3
    timeout_seconds: int | None = None


class RegistryConfig(BaseModel):
    metric: str = "wape"
    min_improvement: float = 0.0
    mlflow_experiment: str = "sis-mlops"
    mlflow_model_name: str = "sis-mlops-forecaster"


class InferenceConfig(BaseModel):
    default_horizon: int = 3
    max_horizon: int = 24


class MonitoringConfig(BaseModel):
    window_months: int = 6
    psi_threshold: float = 0.2
    ks_pvalue: float = 0.05
    drift_share_threshold: float = 0.3
    degradation_tolerance: float = 0.2
    features: list[str] = Field(default_factory=lambda: ["lag_1", "rolling_mean_3"])


class AppConfig(BaseModel):
    """Configuración completa (config.yaml + hyperparameters.yaml)."""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    data: DataConfig
    paths: PathsConfig
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)
    registry: RegistryConfig = Field(default_factory=RegistryConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)

    # ------------------------------------------------------------------ helpers
    def path(self, value: str, root: Path | None = None) -> Path:
        p = Path(value)
        return p if p.is_absolute() else (root or project_root()) / p

    def algorithm_params(self, algorithm: str | None = None) -> dict[str, Any]:
        algo = algorithm or self.model.algorithm
        return dict(self.hyperparameters.get(algo, {}).get("params", {}))

    def search_space(self, algorithm: str | None = None) -> dict[str, Any]:
        algo = algorithm or self.model.algorithm
        return dict(self.hyperparameters.get(algo, {}).get("search_space", {}))


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigurationError(f"No existe el archivo de configuración: {path}")
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_config(
    config_path: str | Path | None = None,
    hyperparameters_path: str | Path | None = None,
    settings: Settings | None = None,
) -> AppConfig:
    """Carga config.yaml + hyperparameters.yaml y aplica overrides de entorno."""
    root = project_root()
    cfg_path = Path(config_path or os.environ.get("SIS_MLOPS_CONFIG", root / "config/config.yaml"))
    hp_path = Path(hyperparameters_path or cfg_path.parent / "hyperparameters.yaml")
    raw = _read_yaml(cfg_path)
    raw["hyperparameters"] = _read_yaml(hp_path) if hp_path.exists() else {}
    try:
        config = AppConfig.model_validate(raw)
    except Exception as exc:  # pragma: no cover - mensaje claro al usuario
        raise ConfigurationError(f"Configuración inválida en {cfg_path}: {exc}") from exc

    settings = settings or get_settings()
    if settings.data_source:
        config.data.source = settings.data_source
    if settings.minio_bucket:
        config.data.bucket = settings.minio_bucket
    return config


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
