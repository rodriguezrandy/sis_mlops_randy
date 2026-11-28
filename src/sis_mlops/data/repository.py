"""Patrón Repository: misma interfaz para leer Parquet desde MinIO o desde disco local."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from sis_mlops.data.minio_client import MinioStorage
from sis_mlops.exceptions import DataSourceError
from sis_mlops.settings import AppConfig, Settings


class ParquetRepository(ABC):
    """Contrato común de las fuentes de la capa Silver."""

    def __init__(self, suffix: str = ".parquet", ignore_patterns: list[str] | None = None):
        self.suffix = suffix
        self.ignore_patterns = ignore_patterns or []

    def _keep(self, name: str) -> bool:
        return name.endswith(self.suffix) and not any(p in name for p in self.ignore_patterns)

    @abstractmethod
    def list_files(self) -> list[str]: ...

    @abstractmethod
    def read(self, name: str, columns: list[str]) -> pd.DataFrame: ...

    @property
    @abstractmethod
    def description(self) -> str: ...


class MinioParquetRepository(ParquetRepository):
    def __init__(self, storage: MinioStorage, bucket: str, prefix: str, **kwargs):
        super().__init__(**kwargs)
        self.storage, self.bucket, self.prefix = storage, bucket, prefix

    def list_files(self) -> list[str]:
        objects = self.storage.list_objects(self.bucket, self.prefix)
        return sorted(o.name for o in objects if self._keep(o.name))

    def read(self, name: str, columns: list[str]) -> pd.DataFrame:
        buffer = self.storage.get_bytes(self.bucket, name)
        return pq.read_table(buffer, columns=columns).to_pandas()

    @property
    def description(self) -> str:
        return f"minio://{self.storage.endpoint}/{self.bucket}/{self.prefix}"


class LocalParquetRepository(ParquetRepository):
    def __init__(self, base_dir: Path, **kwargs):
        super().__init__(**kwargs)
        self.base_dir = Path(base_dir)

    def list_files(self) -> list[str]:
        if not self.base_dir.exists():
            raise DataSourceError(
                f"No existe {self.base_dir}. Genera datos sintéticos con `python main.py seed` "
                "o configura DATA_SOURCE=minio en .env."
            )
        files = (p.relative_to(self.base_dir).as_posix() for p in self.base_dir.rglob("*"))
        return sorted(f for f in files if self._keep(f))

    def read(self, name: str, columns: list[str]) -> pd.DataFrame:
        return pq.read_table(self.base_dir / name, columns=columns).to_pandas()

    @property
    def description(self) -> str:
        return f"local://{self.base_dir}"


def build_repository(config: AppConfig, settings: Settings) -> ParquetRepository:
    """Factory de la fuente de datos según `data.source` (o DATA_SOURCE en .env)."""
    kwargs = {"suffix": config.data.file_suffix, "ignore_patterns": config.data.ignore_patterns}
    if config.data.source == "minio":
        storage = MinioStorage.from_settings(settings)
        return MinioParquetRepository(storage, config.data.bucket, config.data.prefix, **kwargs)
    return LocalParquetRepository(config.path(config.data.local_silver_dir), **kwargs)
