"""Pronóstico recursivo multi-mes: cada predicción alimenta los lags del mes siguiente."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sis_mlops.exceptions import InferenceError
from sis_mlops.features.feature_engineering import add_features
from sis_mlops.logging_config import get_logger
from sis_mlops.persistence.joblib_manager import ModelBundle

logger = get_logger(__name__)


class Forecaster:
    def __init__(self, bundle: ModelBundle):
        self.bundle = bundle
        self.target = bundle.spec.target

    def _select(
        self, regions: list[str] | None, niveles: list[str] | None
    ) -> pd.DataFrame:
        from sis_mlops.data.preprocessing import normalize_nivel, normalize_text

        history = self.bundle.history.copy()
        if regions:
            wanted = {normalize_text(r) for r in regions}
            history = history[history["region"].isin(wanted)]
        if niveles:
            wanted_n = {normalize_nivel(n) for n in niveles}
            history = history[history["nivel_eess"].isin(wanted_n)]
        if history.empty:
            raise InferenceError("Ninguna serie coincide con los filtros de región/nivel")
        return history

    def forecast(
        self,
        horizon: int,
        regions: list[str] | None = None,
        niveles: list[str] | None = None,
        history: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        if horizon < 1:
            raise InferenceError("El horizonte debe ser ≥ 1")
        frame = (history if history is not None else self._select(regions, niveles)).copy()
        frame = frame[["series_id", "region", "nivel_eess", "period", self.target]]
        frame["region"] = frame["region"].astype(str)
        frame["nivel_eess"] = frame["nivel_eess"].astype(str)
        keys = frame[["series_id", "region", "nivel_eess"]].drop_duplicates()
        last = pd.Timestamp(frame["period"].max())
        names = self.bundle.spec.feature_names
        results = []

        for step in range(1, horizon + 1):
            period = last + pd.DateOffset(months=step)
            future = keys.assign(period=period, **{self.target: np.nan})
            frame = pd.concat([frame, future], ignore_index=True)
            feats = add_features(frame, self.bundle.features_config, self.bundle.spec)
            rows = feats[feats["period"] == period]
            preds = np.clip(self.bundle.model.predict(rows[names]), 0, None)
            pred_map = dict(zip(rows["series_id"], preds))
            mask = frame["period"] == period
            frame.loc[mask, self.target] = frame.loc[mask, "series_id"].map(pred_map).astype(float)
            out = rows[["series_id", "region", "nivel_eess", "period"]].copy()
            out["region"] = out["region"].astype(str)
            out["nivel_eess"] = out["nivel_eess"].astype(str)
            out["prediction"] = preds
            out["horizon"] = step
            results.append(out)

        forecast = pd.concat(results, ignore_index=True)
        logger.info("Pronóstico: %d series × %d meses desde %s", len(keys), horizon,
                    (last + pd.DateOffset(months=1)).strftime("%Y-%m"))
        return forecast
