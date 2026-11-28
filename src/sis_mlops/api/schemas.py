"""Esquemas de entrada/salida de la API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    horizon: int = Field(3, ge=1, le=24, description="Meses a pronosticar")
    regions: list[str] | None = Field(None, description="Filtrar regiones (p. ej. ['LIMA', 'Áncash'])")
    niveles: list[str] | None = Field(None, description="Filtrar niveles: 0, I, II, III")

    model_config = {"json_schema_extra": {"example": {"horizon": 3, "regions": ["LIMA"], "niveles": ["I"]}}}


class ForecastItem(BaseModel):
    series_id: str
    region: str
    nivel_eess: str
    period: str
    horizon: int
    prediction: float


class PredictResponse(BaseModel):
    model_version: str | None
    horizon: int
    n_series: int
    national_total: dict[str, float]
    forecasts: list[ForecastItem]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None


class ModelInfoResponse(BaseModel):
    metadata: dict[str, Any]
    registry: dict[str, Any] | None = None
