"""Monitoreo semanal: drift (PSI + KS) y degradación; reentrena si hace falta."""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG(
    dag_id="sis_monitoring_weekly",
    description="Drift y degradación del champion con reentrenamiento automático",
    schedule="0 4 * * 1",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={"owner": "sis-mlops", "retries": 1, "retry_delay": timedelta(minutes=10)},
    tags=["sis", "monitoring"],
) as dag:
    BashOperator(task_id="monitor", bash_command="cd /opt/sis-mlops && python main.py monitor --retrain")
