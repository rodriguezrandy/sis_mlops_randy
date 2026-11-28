"""Inferencia batch: pronóstico a 12 meses con el champion el día 6 de cada mes."""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG(
    dag_id="sis_inference_batch",
    description="Pronóstico recursivo de 12 meses → reports/predictions/",
    schedule="0 6 6 * *",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={"owner": "sis-mlops", "retries": 2, "retry_delay": timedelta(minutes=5)},
    tags=["sis", "inference"],
) as dag:
    BashOperator(task_id="predict", bash_command="cd /opt/sis-mlops && python main.py predict --horizon 12")
