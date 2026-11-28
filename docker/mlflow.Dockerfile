FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1
RUN pip install "mlflow>=2.10,<3" boto3 \
    && groupadd --gid 1000 mlflow && useradd --uid 1000 --gid mlflow --create-home mlflow \
    && mkdir -p /mlflow && chown mlflow:mlflow /mlflow
USER mlflow
EXPOSE 5000
