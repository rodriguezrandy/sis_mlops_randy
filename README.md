# sis-mlops

Pronóstico de las atenciones mensuales del SIS (Perú) con **XGBoost Regressor** y prácticas
MLOps: desde la capa Silver de MinIO (`analitica-datos/silver/sis/`) hasta una API FastAPI.
Arquitectura, algoritmo y decisiones: [docs/PROMPT_Y_ARQUITECTURA.md](docs/PROMPT_Y_ARQUITECTURA.md).

## Inicio rápido (Windows, sin MinIO)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
copy .env.example .env
.venv\Scripts\python.exe main.py seed               # datos sintéticos con el esquema Silver
.venv\Scripts\python.exe main.py pipeline --eda     # ingest → … → train → evaluate → register
.venv\Scripts\python.exe main.py predict --horizon 3
.venv\Scripts\python.exe main.py serve              # http://127.0.0.1:8010/docs
.venv\Scripts\python.exe -m pytest
```

## Con MinIO real

En `.env`: `DATA_SOURCE=minio`, `MINIO_ENDPOINT`, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`
(las credenciales nunca van en el código). Luego `python main.py pipeline --eda --optimize`.

## Comandos

| Comando | Qué hace |
|---|---|
| `seed` | Genera Parquet sintéticos (21 columnas string, tildes inconsistentes, nivel 0) |
| `ingest` | Lee 7 de 21 columnas y pre-agrega por mes cada archivo → `datasets/raw/` |
| `validate` | Reglas de calidad → `reports/validation/validation_report.json` |
| `preprocess` | Periodo, tildes, inválidos, meses vacíos, último mes incompleto, IQR → `datasets/interim/` |
| `eda` | Resumen JSON, reporte Markdown y PNG → `reports/eda/` |
| `features` | 22 variables sin fuga de información → `datasets/processed/` |
| `optimize --n-trials 30` | Optuna (TPE + MedianPruner), CV de ventana expansiva |
| `train` | Split temporal, early stopping, holdout, reentrenamiento con todo el histórico → `models/` |
| `evaluate` | Métricas vs baselines naive / seasonal naive, por serie, gráficos → `reports/evaluation/` |
| `register` | Champion/challenger (local + MLflow si `MLFLOW_TRACKING_URI`) |
| `predict --horizon N` | Pronóstico recursivo → `reports/predictions/` |
| `monitor [--retrain]` | Drift PSI + KS y degradación del WAPE → `reports/monitoring/` |
| `pipeline [--eda] [--optimize]` | Todo encadenado |
| `serve` | API: `/health`, `/model/info`, `/predict`, `/model/reload` (`X-API-Key` si `API_KEY`) |

Cambiar de algoritmo: `model.algorithm: random_forest` en `config/config.yaml` (patrón Strategy).

## Estructura

```
config/            config.yaml (comportamiento) · hyperparameters.yaml (params + Optuna)
src/sis_mlops/     data · features · training · persistence · inference · monitoring · pipelines · api
tests/             unitarias + extremo a extremo (pytest)
notebooks/         exploración de Silver
airflow/dags/      entrenamiento mensual · monitoreo semanal · inferencia batch
docker/            Dockerfiles de MLflow y Airflow
Dockerfile · docker-compose.yml · dvc.yaml · .gitlab-ci.yml · .pre-commit-config.yaml
```

## Despliegue (servidor Contabo, `/u01/sis-mlops`)

```bash
cp .env.example .env    # completar credenciales
mkdir -p datasets models reports experiments logs mlruns
chown -R 1000:1000 datasets models reports experiments logs mlruns   # el contenedor corre como uid 1000
docker compose build api
docker compose run --rm trainer pipeline --eda
docker compose up -d api mlflow
docker compose --profile airflow up -d airflow   # opcional
```

MinIO corre en el host (systemd); los contenedores lo alcanzan en `host.docker.internal:9000`.
API (8010), MLflow (5000) y Airflow (8080) escuchan solo en `127.0.0.1`: acceso por túnel SSH.
El puerto 8000 es de Kong.

## Resultado con datos sintéticos (test holdout, 6 meses)

| Modelo | WAPE |
|---|---|
| XGBoost | 4,0 % |
| Mejora vs mejor baseline | 21,7 % |

El MAPE global alto se debe a las series ínfimas del nivel 0 (igual que con datos reales);
sobre los niveles I/II/III el MAPE es 4,0 %.
