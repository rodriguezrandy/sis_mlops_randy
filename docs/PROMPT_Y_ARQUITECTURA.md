# sis-mlops: prompt, arquitectura y algoritmo

Pronóstico de las atenciones mensuales del Seguro Integral de Salud (SIS) con aprendizaje
supervisado y prácticas MLOps.

| | |
|---|---|
| Proyecto | `sis-mlops` |
| Curso | Gestión de Ingeniería de Datos · 2026-II |
| Algoritmo | **XGBoost Regressor** (árboles de decisión con *gradient boosting*) |
| Tipo de aprendizaje | Supervisado · regresión sobre series de tiempo |
| Fuente | MinIO · `analitica-datos/silver/sis/` (755 Parquet, ~75 M filas, 2017–2025) |
| Despliegue | Docker Compose en un servidor Contabo (Ubuntu 24.04), mismo host que MinIO |

---

## 1. Algoritmo de aprendizaje supervisado

### 1.1 Qué se usó

**XGBoost Regressor** (`xgboost.XGBRegressor`): un *ensemble* de árboles de decisión
entrenados secuencialmente con *gradient boosting*. Cada árbol nuevo corrige los errores
residuales de los anteriores.

Es **aprendizaje supervisado** porque el modelo aprende a partir de ejemplos etiquetados:
para cada serie y mes, las variables predictoras **X** (historia reciente, estacionalidad,
región, nivel) se emparejan con el valor real observado **y** (atenciones de ese mes).

Es **regresión** porque **y** es una cantidad continua (número de atenciones), no una clase.

### 1.2 Formulación del problema

* **Unidad de pronóstico**: una serie por combinación `región × nivel_eess` (75 series).
* **Objetivo (y)**: atenciones del mes *t*.
* **Predictores (X)**: solo información disponible hasta el mes *t − 1* (sin fuga de información).
* **Horizonte**: el modelo predice 1 mes; para 3, 6 o 12 meses se aplica de forma
  **recursiva** (cada predicción alimenta los lags del mes siguiente).
* **Modelo global**: un único XGBoost aprende de las 75 series a la vez; la región y el
  nivel entran como variables categóricas nativas (`enable_categorical=True`).

### 1.3 Variables predictoras (22)

| Grupo | Variables |
|---|---|
| Identidad de la serie | `region`, `nivel_eess` (categóricas) |
| Rezagos (lags) | `lag_1`, `lag_2`, `lag_3`, `lag_6`, `lag_12` |
| Ventanas móviles | `rolling_mean_3/6/12`, `rolling_std_3/6/12` |
| Suavizado y nivel | `ewm_mean` (α = 0,3), `expanding_mean`, `momentum` |
| Calendario | `month`, `quarter`, `year`, `month_sin`, `month_cos`, `time_index` |

### 1.4 Entrenamiento y validación

| Aspecto | Decisión |
|---|---|
| Función de pérdida | `reg:squarederror` |
| Hiperparámetros base | `learning_rate=0.05`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`, `n_estimators=1000`, `tree_method=hist` |
| Partición | **temporal**: train → validación (6 meses) → test (6 meses). Nunca aleatoria. |
| Early stopping | 50 rondas sobre validación (mejor iteración con datos reales: 182) |
| Optimización | Optuna (TPE + MedianPruner) con validación cruzada de ventana expansiva |
| Producción | Tras evaluar, se reentrena con todo el histórico usando el número óptimo de árboles |
| Métrica principal | **WAPE** = Σ\|y − ŷ\| / Σ\|y\| (robusta con series de distinta escala) |
| Referencias (baselines) | *Naive* (repetir el mes anterior) y *seasonal naive* (mismo mes del año anterior) |

### 1.5 Por qué XGBoost

* Captura relaciones no lineales e interacciones (región × estacionalidad × nivel) sin
  especificarlas a mano.
* Maneja variables categóricas y valores faltantes de forma nativa.
* Un solo modelo global aprovecha la información compartida entre las 75 series.
* Es rápido de entrenar (segundos o minutos) y fácil de persistir (UBJSON).
* Interpretable mediante la importancia de variables.

La arquitectura usa el **patrón Strategy**, así que el algoritmo se cambia en
`config.yaml` (`model.algorithm: random_forest`) sin modificar código.

### 1.6 Resultados con datos reales (test jul–dic 2025)

| Modelo | WAPE | MAPE* | R² |
|---|---|---|---|
| **XGBoost** | **4,85 %** | **5,8 %** | **0,991** |
| Baseline: mes anterior | 6,44 % | 7,7 % | 0,990 |
| Baseline: mismo mes del año anterior | 7,16 % | 8,8 % | 0,988 |

\*Sobre los niveles I, II y III; media de 5 semillas. El modelo reduce el error en un
~25 % frente a la mejor referencia.

### 1.7 Experimentos documentados

| Experimento | Resultado | Decisión |
|---|---|---|
| Transformar el objetivo con `log1p` | WAPE empeora de 4,8 % a 8,8 % | Descartado |
| Excluir `nivel_eess = 0` (unidades sin categoría: SAMU, bancos de sangre, equipos itinerantes; 0,04 % del volumen) | WAPE en I/II/III empeora de 4,85 % a 5,18 % (5 semillas) | Se mantiene en el entrenamiento |

El MAPE global alto (54 %) del primer entrenamiento se debía a las 15 series ínfimas del
nivel 0 (~6 atenciones/mes), no a un mal desempeño en los niveles reales.

---

## 2. Arquitectura

### 2.1 Decisión arquitectónica (ADR-001)

**Monolito modular en Python**, no microservicios. Un único paquete instalable
(`src/sis_mlops`) con módulos separados por responsabilidad. MinIO, MLflow, Airflow y Kong
son **servicios externos integrados**, no componentes que se desarrollen de nuevo. La
separación por módulos permite migrar después a servicios independientes sin reescribir.

### 2.2 Vista lógica

```mermaid
flowchart LR
    subgraph MINIO["MinIO · analitica-datos"]
        S["silver/sis/<br/>755 Parquet · ~75 M filas"]
    end

    subgraph APP["sis-mlops (monolito modular Python)"]
        direction TB
        D["data/<br/>ingesta · validación · preprocesamiento · EDA"]
        F["features/<br/>lags · ventanas · calendario"]
        T["training/<br/>split temporal · XGBoost · Optuna · métricas"]
        P["persistence/<br/>Joblib + UBJSON · registro champion/challenger"]
        I["inference/<br/>pronóstico recursivo"]
        M["monitoring/<br/>drift PSI/KS · degradación"]
        A["api/<br/>FastAPI /predict"]
        D --> F --> T --> P --> I --> A
        P --> M
    end

    S -->|"proyección de columnas<br/>+ pre-agregación mensual"| D
    P -.-> MLF["MLflow<br/>Model Registry"]
    A --> U["Usuarios / sistemas"]
    AF["Apache Airflow"] -.->|"orquesta"| APP
```

### 2.3 Flujo de datos

```
MinIO Silver (ano, mes, region, nivel_eess, sexo, grupo_edad, atenciones, …: todo str)
  │ ingest      Lee solo 7 de 21 columnas y pre-agrega cada archivo por mes
  ▼             (~75 M filas → 82.659 filas)                 datasets/raw/
  │ validate    Reglas de calidad (columnas, nulos, tipos, cobertura, continuidad)
  │ preprocess  Periodo = año+mes · normaliza tildes · descarta inválidos ·
  ▼             completa meses vacíos · recorta outliers (IQR) → 75 series × 108 meses
  │                                                          datasets/interim/
  │ features    22 variables sin fuga de información         datasets/processed/
  ▼
  │ train       Split temporal → XGBoost con early stopping → evaluación holdout →
  ▼             reentrenamiento con todo el histórico        models/ (joblib + ubj)
  │ evaluate    Métricas vs baselines · gráficos · métricas por serie   reports/evaluation/
  │ register    Promueve a champion solo si mejora el WAPE   models/registry/
  ▼
  │ predict     Pronóstico recursivo multi-mes               reports/predictions/  · API
  │ monitor     Drift (PSI + Kolmogorov-Smirnov) y degradación → reentrenamiento
```

### 2.4 Estructura del proyecto

```
sis-mlops/
├── config/
│   ├── config.yaml              Comportamiento (columnas, features, split, modelo, monitoreo)
│   └── hyperparameters.yaml     Parámetros y espacio de búsqueda de Optuna por algoritmo
├── src/sis_mlops/
│   ├── settings.py              Configuración tipada (Pydantic) YAML + .env
│   ├── cli.py                   Comandos de main.py (Typer)
│   ├── exceptions.py · logging_config.py
│   ├── data/                    minio_client · ingestion · validation · preprocessing · eda · synthetic
│   ├── features/                feature_engineering
│   ├── training/                split · trainer (Strategy + Factory) · evaluator · optimization
│   ├── persistence/             joblib_manager · model_registry · mlflow_pyfunc
│   ├── inference/               predictor
│   ├── monitoring/              data_drift · model_performance
│   ├── pipelines/               steps · training_pipeline · inference_pipeline
│   └── api/                     main · schemas
├── tests/                       Unitarias + extremo a extremo (pytest)
├── notebooks/                   Experimentación (reutiliza el paquete)
├── airflow/dags/                Entrenamiento mensual · monitoreo semanal · inferencia batch
├── docker/                      Dockerfiles de MLflow y Airflow
├── datasets/ models/ experiments/ reports/ logs/
├── main.py · pyproject.toml · Dockerfile · docker-compose.yml · dvc.yaml · .gitlab-ci.yml
└── docs/PROMPT_Y_ARQUITECTURA.md
```

### 2.5 Patrones de diseño

| Patrón | Aplicación |
|---|---|
| Pipeline | `Pipeline` y `PipelineStep`: etapas encadenables o ejecutables por separado |
| Strategy | `ModelStrategy` → `XGBoostStrategy`, `RandomForestStrategy` |
| Factory | `ModelFactory` (modelos) y `build_repository` (fuente de datos) |
| Repository | `MinioParquetRepository` y `LocalParquetRepository` tras un mismo contrato |
| Adapter | `MinioStorage` (SDK MinIO) y `MLflowModelRegistry` (MLflow) |
| Dependency Injection | Las etapas reciben un `PipelineContext` (config, settings, store) |
| Configuration | YAML versionado para el comportamiento; `.env` para los secretos |

### 2.6 Vista de despliegue

```mermaid
flowchart TB
    subgraph HOST["Servidor Contabo · Ubuntu 24.04 · /u01"]
        MINIO["MinIO (systemd)<br/>:9000 API · :9001 consola<br/>/u01/minio-data"]
        KONG["Kong API Gateway<br/>:8000"]
        subgraph DOCKER["Docker Compose · /u01/sis-mlops"]
            API["sis-mlops-api<br/>FastAPI · 127.0.0.1:8010"]
            TR["trainer (job)<br/>python main.py pipeline"]
            MLF["mlflow<br/>127.0.0.1:5000"]
            AF["airflow (perfil)<br/>127.0.0.1:8080"]
        end
        VOL[("datasets · models · reports<br/>experiments · logs")]
    end
    TR -->|host.docker.internal:9000| MINIO
    API --- VOL
    TR --- VOL
    AF -->|ejecuta CLI| TR
    MLF -->|artefactos S3| MINIO
    KONG -.->|publicación futura con HTTPS| API
    DEV["PC del desarrollador"] -->|túnel SSH| HOST
    GL["GitLab CI/CD"] -->|lint · test · build · deploy SSH| HOST
```

* Los contenedores llegan al MinIO del host por `host.docker.internal` (`host-gateway`);
  `ufw` permite el puerto 9000 solo desde las redes de Docker.
* API, MLflow y Airflow escuchan solo en `127.0.0.1`; se accede por túnel SSH. La
  publicación externa se hará a través de Kong.
* El puerto 8000 lo usa Kong; la API usa el 8010 (`API_PORT` en `.env`).

### 2.7 Ciclo de vida MLOps

| Fase | Herramienta |
|---|---|
| Versionado de código | Git / GitLab |
| Versionado de datos y pipeline | DVC (`dvc.yaml`) |
| Experimentos y registro | MLflow + registro local champion/challenger |
| Calidad | ruff · mypy · pytest (28 pruebas) · pre-commit |
| CI/CD | GitLab: lint → test → build (imagen) → deploy manual por SSH |
| Orquestación | Airflow: entrenamiento mensual, monitoreo semanal, inferencia batch |
| Servicio | FastAPI (`/health`, `/model/info`, `/predict`, `/model/reload`) |
| Monitoreo | PSI + KS (drift) y degradación del WAPE → reentrenamiento automático |

### 2.8 Comandos

```bash
python main.py ingest | validate | eda | preprocess | features
python main.py optimize --n-trials 30
python main.py train | evaluate | register
python main.py predict --horizon 3
python main.py monitor --retrain
python main.py pipeline --eda --optimize
python main.py serve

# Servidor
docker compose build api
docker compose run --rm trainer pipeline --eda
docker compose up -d api
```

---

## 3. Prompt para construir el proyecto

Prompt reutilizable para reconstruir o extender el proyecto con un asistente de IA.
Resume las decisiones tomadas durante la construcción.

````markdown
# Rol
Actúa como ingeniero de MLOps senior. Construye un proyecto Python completo, listo para
producción, aplicando las mejores prácticas de arquitectura y desarrollo.

# Objetivo
Proyecto `sis-mlops`: pronosticar las atenciones mensuales del Seguro Integral de Salud
(SIS, Perú) con aprendizaje supervisado (XGBoost Regressor), desde la capa Silver de un
data lake en MinIO hasta una API de predicción, con orquestación y monitoreo.

# Datos (capa Silver, MinIO)
- Bucket `analitica-datos`, prefijo `silver/sis/anio=YYYY/semestre=.../*.parquet`.
- 755 Parquet de ~100.000 filas (~75 M filas, ~900 MB, 2017–2025). Hay `_SUCCESS.json`
  que deben ignorarse.
- 21 columnas, TODAS de tipo string: ano, mes ("04"), region, provincia, ubigeo_distrito,
  distrito, cod_unidad_ejecutora, desc_unidad_ejecutora, cod_ipress, ipress, nivel_eess
  (0, I, II, III), plan_seguro, cod_servicio, desc_servicio, sexo, grupo_edad, atenciones,
  y columnas de linaje _anio_origen, _semestre_origen, _archivo_origen, _archivo_interno.
- No hay columna de fecha: el periodo se construye con ano + mes.
- Valores con tildes inconsistentes (ÁNCASH/ANCASH) y vacíos en provincia/distrito.

# Requisitos funcionales
1. Ingesta escalable: leer solo las columnas necesarias de cada Parquet y pre-agregar por
   mes al leer (no cargar 75 M filas en memoria). Fuente intercambiable MinIO/local.
2. Validación de calidad con reporte JSON (columnas requeridas, nulos, objetivo numérico
   y no negativo, duplicados, cobertura y continuidad temporal).
3. EDA reproducible: resumen JSON, reporte Markdown y gráficos PNG.
4. Preprocesamiento: normalizar texto y tildes, descartar inválidos, completar meses
   vacíos con 0, detectar el último mes incompleto, recortar outliers (IQR) por serie.
5. Features sin fuga de información: lags (1, 2, 3, 6, 12), medias y desvíos móviles
   (3, 6, 12), EWM, media expansiva, momentum, calendario cíclico, región y nivel como
   categóricas.
6. Modelo global XGBoost (una serie por región × nivel), partición temporal
   train/validación/test, early stopping, reentrenamiento final con todo el histórico.
7. Optimización con Optuna y validación cruzada de ventana expansiva.
8. Evaluación con MAE, RMSE, MAPE, sMAPE, WAPE (principal) y R², comparada con baselines
   naive y seasonal naive; métricas por serie y gráficos.
9. Persistencia en Joblib (bundle completo) y UBJSON (booster nativo).
10. Registro champion/challenger (local + MLflow); promover solo si mejora la métrica.
11. Pronóstico recursivo multi-mes y API FastAPI (/health, /model/info, /predict,
    /model/reload) con API key opcional.
12. Monitoreo: drift (PSI + Kolmogorov-Smirnov) y degradación → reentrenamiento.
13. Datos sintéticos con el mismo esquema Silver para desarrollar y probar sin MinIO.

# Arquitectura y estándares
- Monolito modular, paquete instalable con src layout:
  data/, features/, training/, persistence/, inference/, monitoring/, pipelines/, api/.
- Patrones: Pipeline, Strategy (algoritmos intercambiables), Factory, Repository,
  Adapter (MinIO, MLflow), Dependency Injection, Configuration (YAML + .env).
- Configuración tipada con Pydantic; secretos solo en .env (nunca en el código).
- CLI única: `python main.py <comando>` (ingest, validate, eda, preprocess, features,
  optimize, train, evaluate, register, predict, monitor, pipeline, serve, seed).
- Calidad: type hints, ruff, mypy, pytest (unitarias + extremo a extremo), pre-commit.
- Logging centralizado (consola + archivo rotativo); excepciones de dominio.

# Infraestructura
- Docker multi-stage, usuario no root, healthcheck.
- docker-compose para un único servidor donde MinIO YA corre como servicio systemd:
  conectar por host.docker.internal (host-gateway); servicios api, trainer (job),
  mlflow (artefactos en MinIO) y airflow (perfil); puertos solo en 127.0.0.1;
  carpetas del proyecto montadas para ver los resultados.
- DVC para el pipeline reproducible; GitLab CI (lint → test → build → deploy por SSH).
- DAGs de Airflow: entrenamiento mensual, monitoreo semanal, inferencia batch.
- Servidor: Ubuntu 24.04, proyecto en /u01/sis-mlops; Kong ocupa el puerto 8000.

# Entregables
Código completo, pruebas que pasen, README con arquitectura, comandos, metodología y
pasos de despliegue. Verificar todo de extremo a extremo antes de entregar.
````
