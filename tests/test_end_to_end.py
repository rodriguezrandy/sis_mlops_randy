"""Prueba extremo a extremo: datos sintéticos → pipeline → registro → predicción → API → monitoreo."""

import json

import pandas as pd
from fastapi.testclient import TestClient
from pydantic import SecretStr

from sis_mlops.api.main import create_app
from sis_mlops.data.synthetic import generate_silver
from sis_mlops.pipelines.steps import MonitorStep, PipelineContext, PredictStep, RegisterStep
from sis_mlops.pipelines.training_pipeline import build_training_pipeline


def test_full_pipeline(config, settings, project):
    generate_silver(config.path(config.data.local_silver_dir), 2020, 2024, n_regions=4,
                    rows_per_file=5000)
    ctx = PipelineContext(config, settings, root=project)

    results = build_training_pipeline(eda=True, optimize=True, n_trials=3).run(ctx)
    assert results["validate"]["passed"]
    assert results["register"]["promoted"] and results["register"]["version"] == "v1"
    metrics = results["evaluate"]["metrics"]
    assert metrics["wape"] < 20

    for f in ("eda/eda_summary.json", "eda/eda_report.md", "eda/serie_total.png",
              "evaluation/evaluation.json", "evaluation/metrics_by_series.csv",
              "validation/validation_report.json"):
        assert (project / "reports" / f).exists(), f
    assert (project / "models" / "model_bundle.joblib").exists()
    assert (project / "models" / "model.ubj").exists()
    assert (project / "experiments" / "optuna_best_params.json").exists()

    # Un segundo registro con la misma métrica no supera al champion → challenger.
    second = RegisterStep().run(PipelineContext(config, settings, root=project))
    assert second["stage"] == "challenger" and not second["promoted"]

    forecast = PredictStep(horizon=3).run(ctx)
    assert forecast["rows"] == ctx.store["forecast"]["series_id"].nunique() * 3
    latest = pd.read_csv(project / "reports" / "predictions" / "forecast_latest.csv")
    assert (latest["prediction"] >= 0).all()
    assert len(forecast["national_total"]) == 3

    report = MonitorStep(retrain=False, refresh=False).run(ctx)
    assert "drift" in report and report["performance"]["evaluated"]
    saved = json.loads((project / "reports" / "monitoring" / "monitoring_latest.json").read_text("utf-8"))
    assert saved["model_version"] == "v1"

    # API con API key
    settings.api_key = SecretStr("secreto-de-prueba")
    with TestClient(create_app(PipelineContext(config, settings, root=project), settings)) as client:
        health = client.get("/health").json()
        assert health["model_loaded"] and health["model_version"] == "v1"
        assert client.get("/model/info").json()["metadata"]["n_features"] == 22
        assert client.post("/predict", json={"horizon": 2}).status_code == 401
        resp = client.post("/predict", json={"horizon": 2, "regions": ["Áncash"], "niveles": ["I"]},
                           headers={"X-API-Key": "secreto-de-prueba"})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["n_series"] == 1 and len(body["forecasts"]) == 2
        assert client.post("/predict", json={"horizon": 1, "regions": ["NARNIA"]},
                           headers={"X-API-Key": "secreto-de-prueba"}).status_code == 400
        assert client.post("/model/reload", headers={"X-API-Key": "secreto-de-prueba"}).status_code == 200
