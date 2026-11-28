"""API FastAPI de pronóstico: /health, /model/info, /predict, /model/reload."""

from __future__ import annotations

import hmac
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, status

from sis_mlops import __version__
from sis_mlops.api.schemas import (
    ForecastItem,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)
from sis_mlops.exceptions import InferenceError, ModelNotFoundError
from sis_mlops.inference.predictor import Forecaster
from sis_mlops.logging_config import get_logger
from sis_mlops.pipelines.steps import PipelineContext
from sis_mlops.settings import Settings, get_settings, load_config

logger = get_logger(__name__)


class ModelService:
    """Mantiene el modelo en memoria y permite recargarlo sin reiniciar."""

    def __init__(self, ctx: PipelineContext):
        self.ctx = ctx
        self.forecaster: Forecaster | None = None

    def load(self) -> None:
        try:
            self.forecaster = Forecaster(self.ctx.load_serving_bundle())
            logger.info("Modelo cargado: %s", self.forecaster.bundle.version or "sin versión")
        except ModelNotFoundError as exc:
            self.forecaster = None
            logger.warning("API sin modelo: %s", exc)

    def require(self) -> Forecaster:
        if self.forecaster is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                                "No hay modelo disponible. Entrena con `python main.py pipeline`.")
        return self.forecaster


def create_app(ctx: PipelineContext | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    ctx = ctx or PipelineContext(load_config(settings=settings), settings)
    service = ModelService(ctx)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        service.load()
        yield

    app = FastAPI(title="sis-mlops API", version=__version__, lifespan=lifespan,
                  description="Pronóstico de atenciones mensuales del SIS (XGBoost).")
    app.state.service = service

    def verify_key(x_api_key: str | None = Header(default=None)) -> None:
        expected = settings.api_key.get_secret_value() if settings.api_key else ""
        if expected and not (x_api_key and hmac.compare_digest(x_api_key, expected)):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "API key inválida o ausente (X-API-Key)")

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        f = service.forecaster
        return HealthResponse(status="ok", model_loaded=f is not None,
                              model_version=f.bundle.version if f else None)

    @app.get("/model/info", response_model=ModelInfoResponse)
    def model_info() -> ModelInfoResponse:
        f = service.require()
        return ModelInfoResponse(metadata=f.bundle.metadata(), registry=ctx.registry().info())

    @app.post("/predict", response_model=PredictResponse, dependencies=[Depends(verify_key)])
    def predict(req: PredictRequest) -> PredictResponse:
        f = service.require()
        if req.horizon > ctx.config.inference.max_horizon:
            raise HTTPException(422, f"horizon máximo = {ctx.config.inference.max_horizon}")
        try:
            df = f.forecast(req.horizon, req.regions, req.niveles)
        except InferenceError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
        totals = df.groupby("period")["prediction"].sum()
        items: list[dict[str, Any]] = [
            {**r, "period": r["period"].strftime("%Y-%m"), "prediction": round(float(r["prediction"]), 2)}
            for r in df.to_dict(orient="records")
        ]
        return PredictResponse(
            model_version=f.bundle.version,
            horizon=req.horizon,
            n_series=int(df["series_id"].nunique()),
            national_total={p.strftime("%Y-%m"): round(float(v), 2) for p, v in totals.items()},
            forecasts=[ForecastItem(**i) for i in items],
        )

    @app.post("/model/reload", response_model=HealthResponse, dependencies=[Depends(verify_key)])
    def reload_model() -> HealthResponse:
        service.load()
        return health()

    return app


def __getattr__(name: str) -> Any:
    # `uvicorn sis_mlops.api.main:app` crea la app de forma diferida.
    if name == "app":
        return create_app()
    raise AttributeError(name)
