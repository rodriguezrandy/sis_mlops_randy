FROM apache/airflow:2.10.3-python3.12
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
USER airflow
WORKDIR /opt/sis-mlops
COPY --chown=airflow:root pyproject.toml README.md main.py ./
COPY --chown=airflow:root src ./src
RUN pip install --no-cache-dir ".[mlflow]"
