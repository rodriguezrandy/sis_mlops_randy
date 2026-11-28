import pandas as pd
import pytest

from sis_mlops.data.ingestion import ingest
from sis_mlops.data.preprocessing import (
    clip_outliers_iqr,
    detect_incomplete_last_month,
    normalize_nivel,
    normalize_text,
    preprocess,
)
from sis_mlops.data.repository import LocalParquetRepository, build_repository
from sis_mlops.data.synthetic import SILVER_COLUMNS, generate_silver
from sis_mlops.data.validation import validate, validate_or_raise
from sis_mlops.exceptions import DataSourceError, DataValidationError


def test_normalize_text_removes_accents():
    assert normalize_text(" Áncash ") == "ANCASH"
    assert normalize_text("san  martín") == "SAN MARTIN"
    assert normalize_text(None) is pd.NA


@pytest.mark.parametrize("raw, expected", [("I", "I"), ("ii", "II"), ("3", "III"), ("0", "0"),
                                           ("nivel II", "II"), ("X", pd.NA)])
def test_normalize_nivel(raw, expected):
    assert normalize_nivel(raw) is expected or normalize_nivel(raw) == expected


def test_detect_incomplete_last_month():
    full = pd.Series([100, 102, 98, 101, 99, 100, 103])
    assert not detect_incomplete_last_month(full, 0.6, 6)
    assert detect_incomplete_last_month(pd.Series([100, 102, 98, 101, 99, 100, 30]), 0.6, 6)


def test_clip_outliers_iqr():
    s = pd.Series([10.0] * 10 + [11.0] * 10 + [1000.0])
    assert clip_outliers_iqr(s, 3.0).max() < 1000


@pytest.fixture()
def silver_dir(config, project):
    out = config.path(config.data.local_silver_dir)
    generate_silver(out, start_year=2021, end_year=2024, n_regions=3, rows_per_file=2000)
    return out


def test_synthetic_schema_and_success_files(silver_dir):
    repo = LocalParquetRepository(silver_dir, ignore_patterns=["_SUCCESS"])
    files = repo.list_files()
    assert files and all(f.endswith(".parquet") for f in files)
    assert list((silver_dir).rglob("_SUCCESS.json"))
    df = pd.read_parquet(silver_dir / files[0])
    assert list(df.columns) == SILVER_COLUMNS
    assert all(pd.api.types.is_string_dtype(df[c]) for c in df.columns)


def test_ingest_preaggregates(config, settings, silver_dir):
    repo = build_repository(config, settings)
    raw = ingest(repo, config)
    assert set(config.data.group_columns) <= set(raw.columns)
    assert raw.attrs["source_rows"] > len(raw)
    assert not raw.duplicated(subset=config.data.group_columns).any()


def test_validation_and_preprocess(config, settings, silver_dir, tmp_path):
    raw = ingest(build_repository(config, settings), config)
    report = validate(raw, config)
    assert report.passed, report.to_dict()
    series, info = preprocess(raw, config)
    # Las tildes inconsistentes (ÁNCASH/ANCASH) se unifican en una sola serie.
    assert series["region"].str.contains("Á").sum() == 0
    assert info.n_periods == 48
    counts = series.groupby("series_id").size()
    assert (counts == 48).all()  # rejilla completa


def test_validation_fails_on_negative_target(config, tmp_path):
    bad = pd.DataFrame({"ano": ["2020"], "mes": ["01"], "region": ["LIMA"], "nivel_eess": ["I"],
                        "sexo": ["F"], "grupo_edad": ["18-29"], "atenciones": [-5]})
    with pytest.raises(DataValidationError):
        validate_or_raise(bad, config, tmp_path / "r.json")


def test_local_repository_missing_dir(tmp_path):
    with pytest.raises(DataSourceError):
        LocalParquetRepository(tmp_path / "nope").list_files()
