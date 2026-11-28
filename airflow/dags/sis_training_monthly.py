"""Entrenamiento mensual: pipeline completo con EDA el día 5 de cada mes."""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT = "cd /opt/sis-mlops && python main.py"
DEFAULTS = {"owner": "sis-mlops", "retries": 1, "retry_delay": timedelta(minutes=10)}

with DAG(
    dag_id="sis_training_monthly",
    description="Ingesta Silver → validación → features → entrenamiento → evaluación → registro",
    schedule="0 3 5 * *",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args=DEFAULTS,
    tags=["sis", "training"],
) as dag:
    ingest = BashOperator(task_id="ingest", bash_command=f"{PROJECT} ingest")
    validate = BashOperator(task_id="validate", bash_command=f"{PROJECT} validate")
    preprocess = BashOperator(task_id="preprocess", bash_command=f"{PROJECT} preprocess")
    eda = BashOperator(task_id="eda", bash_command=f"{PROJECT} eda")
    features = BashOperator(task_id="features", bash_command=f"{PROJECT} features")
    train = BashOperator(task_id="train", bash_command=f"{PROJECT} train")
    evaluate = BashOperator(task_id="evaluate", bash_command=f"{PROJECT} evaluate")
    register = BashOperator(task_id="register", bash_command=f"{PROJECT} register")

    ingest >> validate >> preprocess >> [eda, features]
    features >> train >> evaluate >> register
