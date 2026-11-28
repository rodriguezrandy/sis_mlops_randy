"""Adapter sobre el SDK de MinIO: expone solo las operaciones que necesita el proyecto."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from io import BytesIO

from sis_mlops.exceptions import DataSourceError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import Settings

logger = get_logger(__name__)


@dataclass(frozen=True)
class StoredObject:
    name: str
    size: int
    last_modified: datetime | None = None


class MinioStorage:
    """Adapter (patrón Adapter) del cliente `minio.Minio`."""

    def __init__(self, endpoint: str, access_key: str, secret_key: str, secure: bool = False):
        try:
            from minio import Minio
        except ImportError as exc:  # pragma: no cover
            raise DataSourceError("Falta el paquete 'minio' (pip install minio)") from exc
        self._client = Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=secure)
        self.endpoint = endpoint

    @classmethod
    def from_settings(cls, settings: Settings) -> MinioStorage:
        if not settings.minio_access_key or not settings.minio_secret_key:
            raise DataSourceError(
                "Faltan MINIO_ACCESS_KEY / MINIO_SECRET_KEY en .env (ver .env.example)."
            )
        return cls(
            endpoint=settings.minio_endpoint,
            access_key=settings.minio_access_key.get_secret_value(),
            secret_key=settings.minio_secret_key.get_secret_value(),
            secure=settings.minio_secure,
        )

    def list_objects(self, bucket: str, prefix: str) -> list[StoredObject]:
        try:
            return [
                StoredObject(o.object_name, int(o.size or 0), o.last_modified)
                for o in self._client.list_objects(bucket, prefix=prefix, recursive=True)
                if o.object_name
            ]
        except Exception as exc:
            raise DataSourceError(f"No se pudo listar s3://{bucket}/{prefix}: {exc}") from exc

    def get_bytes(self, bucket: str, name: str) -> BytesIO:
        response = None
        try:
            response = self._client.get_object(bucket, name)
            return BytesIO(response.read())
        except Exception as exc:
            raise DataSourceError(f"No se pudo leer s3://{bucket}/{name}: {exc}") from exc
        finally:
            if response is not None:
                response.close()
                response.release_conn()

    def bucket_exists(self, bucket: str) -> bool:
        return bool(self._client.bucket_exists(bucket))
