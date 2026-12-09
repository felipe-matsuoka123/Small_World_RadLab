#!/usr/bin/env bash
set -euo pipefail

echo "[OpenRad Airflow] Running database migrations..."
airflow db migrate

echo "[OpenRad Airflow] Ensuring admin user (admin / admin)..."
airflow users create \
    --username admin \
    --firstname OpenRad \
    --lastname Admin \
    --role Admin \
    --email admin@openrad.local \
    --password admin >/dev/null 2>&1 || true

echo "[OpenRad Airflow] Configuring gpu_pool (slots=1 for single RTX 4060)..."
airflow pools set gpu_pool 1 "Single GPU slot protecting the 8GB RTX 4060"

echo "[OpenRad Airflow] Starting scheduler & webserver..."
airflow scheduler &
exec airflow webserver --port 8080
