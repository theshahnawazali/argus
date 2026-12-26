FROM ghcr.io/mlflow/mlflow:v3.16.0

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt
