"""Excepciones de dominio del proyecto."""


class SisMlopsError(Exception):
    """Base de todas las excepciones del proyecto."""


class ConfigurationError(SisMlopsError):
    """Configuración ausente o inválida."""


class DataSourceError(SisMlopsError):
    """No se pudo leer la fuente de datos (MinIO o local)."""


class DataValidationError(SisMlopsError):
    """Los datos no cumplen las reglas de calidad."""


class TrainingError(SisMlopsError):
    """Fallo durante el entrenamiento o la evaluación."""


class ModelNotFoundError(SisMlopsError):
    """No hay un modelo entrenado o registrado disponible."""


class InferenceError(SisMlopsError):
    """Fallo durante la generación del pronóstico."""
