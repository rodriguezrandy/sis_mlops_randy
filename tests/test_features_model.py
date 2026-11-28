import numpy as np
import pandas as pd
import pytest

from sis_mlops.exceptions import TrainingError
from sis_mlops.features.feature_engineering import add_features, build_spec, training_frame
from sis_mlops.monitoring.data_drift import detect_drift, psi
from sis_mlops.settings import FeaturesConfig
from sis_mlops.training.trainer import ModelFactory, train_and_evaluate


def test_22_features(series):
    cfg = FeaturesConfig()
    spec = build_spec(series, cfg)
    assert len(spec.feature_names) == 22
    feats = add_features(series, cfg, spec)
    assert set(spec.feature_names) <= set(feats.columns)
    assert isinstance(feats["region"].dtype, pd.CategoricalDtype)


def test_no_leakage(series):
    """Cambiar el valor del mes t no altera las variables del mes t."""
    cfg = FeaturesConfig()
    spec = build_spec(series, cfg)
    base = add_features(series, cfg, spec)
    sid, period = series["series_id"].iloc[0], series["period"].iloc[30]
    modified = series.copy()
    mask = (modified["series_id"] == sid) & (modified["period"] == period)
    modified.loc[mask, "atenciones"] *= 100
    changed = add_features(modified, cfg, spec)
    row = (base["series_id"] == sid) & (base["period"] == period)
    numeric = [c for c in spec.feature_names if c not in ("region", "nivel_eess")]
    pd.testing.assert_frame_equal(base.loc[row, numeric].reset_index(drop=True),
                                  changed.loc[row, numeric].reset_index(drop=True))
    lag_row = (base["series_id"] == sid) & (base["period"] == period + pd.DateOffset(months=1))
    assert changed.loc[lag_row, "lag_1"].iloc[0] == pytest.approx(base.loc[lag_row, "lag_1"].iloc[0] * 100)


def test_lag_values(series):
    cfg = FeaturesConfig()
    feats = add_features(series, cfg, build_spec(series, cfg))
    g = feats[feats["series_id"] == feats["series_id"].iloc[0]].reset_index(drop=True)
    assert g.loc[12, "lag_12"] == g.loc[0, "atenciones"]
    assert g.loc[5, "lag_1"] == g.loc[4, "atenciones"]


@pytest.mark.parametrize("algorithm", ["xgboost", "random_forest"])
def test_strategies_train_and_beat_naive(series, algorithm):
    cfg = FeaturesConfig()
    spec = build_spec(series, cfg)
    data = training_frame(add_features(series, cfg, spec), cfg, "atenciones")
    params = ({"n_estimators": 200, "learning_rate": 0.1, "max_depth": 4} if algorithm == "xgboost"
              else {"n_estimators": 100})
    result = train_and_evaluate(data, spec.feature_names, "atenciones", algorithm, params, 6, 6, 20)
    assert result.holdout_metrics["wape"] < 15
    assert len(result.test_predictions) == series["series_id"].nunique() * 6
    assert result.final_model.feature_importance()


def test_factory_unknown_algorithm():
    with pytest.raises(TrainingError):
        ModelFactory.create("svm")


def test_psi_and_drift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 2000)
    assert psi(ref, rng.normal(0, 1, 2000)) < 0.1
    assert psi(ref, rng.normal(3, 1, 2000)) > 0.2
    report = detect_drift(pd.DataFrame({"a": ref}), pd.DataFrame({"a": rng.normal(3, 1, 500)}), ["a"])
    assert report["drift_detected"]
