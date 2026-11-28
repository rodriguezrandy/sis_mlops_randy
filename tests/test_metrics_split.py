import numpy as np
import pytest

from sis_mlops.exceptions import TrainingError
from sis_mlops.training.metrics import mape, regression_metrics, smape, wape
from sis_mlops.training.split import expanding_window_folds, temporal_split


def test_wape_and_mape_basic():
    y, p = [100, 200, 0], [110, 190, 5]
    assert wape(y, p) == pytest.approx(25 / 300 * 100)
    assert mape(y, p) == pytest.approx((0.1 + 0.05) / 2 * 100)  # ignora y = 0
    assert smape([1, 2], [1, 2]) == 0


def test_regression_metrics_perfect():
    m = regression_metrics(np.arange(1, 10), np.arange(1, 10))
    assert m["mae"] == 0 and m["wape"] == 0 and m["r2"] == pytest.approx(1.0)


def test_temporal_split_is_ordered(series):
    split = temporal_split(series, 6, 6)
    assert split.train["period"].max() < split.validation["period"].min()
    assert split.validation["period"].max() < split.test["period"].min()
    assert split.test["period"].nunique() == 6


def test_temporal_split_rejects_short_history(series):
    short = series[series["period"] < series["period"].min() + np.timedelta64(300, "D")]
    with pytest.raises(TrainingError):
        temporal_split(short, 6, 6)


def test_expanding_window_folds_grow(series):
    folds = list(expanding_window_folds(series, 3, 6))
    assert len(folds) == 3
    sizes = [len(train) for train, _ in folds]
    assert sizes == sorted(sizes)
    for train, val in folds:
        assert train["period"].max() < val["period"].min()
