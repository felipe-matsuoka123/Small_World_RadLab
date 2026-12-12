#!/usr/bin/env bash
set -euo pipefail

# Small World Rad Lab — One-Command Local Launcher
# Usage:
#   ./start.sh          (default: CPU mock mode — works on any laptop, no GPU or HF_TOKEN needed)
#   ./start.sh mock     (CPU mock mode)
#   ./start.sh llama    (Fast CUDA GGUF via llama.cpp + MedGemma 2 E4B + full Thinking mode)
#   ./start.sh gpu      (PyTorch Transformers + 4-bit NF4 MedGemma 2 E4B)

cd "$(dirname "$0")"
MODE="${1:-mock}"

# 1. Ensure a cohort exists (falls back to synthetic phantoms if the user hasn't imported a dataset yet)
if [ ! -f data/er_cohort/cohort_manifest.json ]; then
  echo "No dataset found in ./data/er_cohort — generating synthetic demo cohort..."
  python3 scripts/generate_demo_cohort.py
fi

require_hf_token() {
  if [ ! -f .env ]; then
    cp .env.example .env
    echo "Created .env from .env.example."
    echo "Please add your Hugging Face token (HF_TOKEN=hf_...) after accepting terms at:"
    echo "  https://huggingface.co/google/medgemma-2-E4B-it"
    exit 1
  fi
  if grep -q "hf_paste_your_token_here" .env || ! grep -q "^HF_TOKEN=hf_" .env; then
    echo "ERROR: Please set a valid HF_TOKEN=hf_... in .env before running GPU/llama mode."
    echo "Accept model terms at: https://huggingface.co/google/medgemma-2-E4B-it"
    exit 1
  fi
}

# 2. Launch Docker Compose in mock, llama.cpp (fast GGUF CUDA), or PyTorch GPU mode
if [ "$MODE" = "llama" ] || [ "$MODE" = "llamacpp" ]; then
  require_hf_token
  echo "Starting Small World Rad Lab in Fast llama.cpp CUDA Mode (MedGemma 2 E4B GGUF)..."
  docker compose -f docker-compose.yml -f docker-compose.llamacpp.yml up -d --build
elif [ "$MODE" = "gpu" ]; then
  require_hf_token
  echo "Starting Small World Rad Lab in Local GPU Mode (MedGemma-2-E4B-IT 4-bit NF4)..."
  docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
else
  echo "Starting Small World Rad Lab in CPU Mock Mode (no GPU or token required)..."
  docker compose up -d --build
fi

# 3. Wait for Orthanc PACS & seed historical prior exams (idempotent)
echo "Waiting for Orthanc PACS (:8042) and Dashboard (:8500)..."
for _ in $(seq 1 30); do
  if curl -sf http://localhost:8042/system >/dev/null 2>&1 && curl -sf http://localhost:8500/api/studies >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

PRIOR_COUNT=$(docker exec openrad-postgres psql -U openrad -d openrad_audit -tAc \
  "SELECT COUNT(*) FROM ai_audit_log WHERE report_status = 'HISTORICAL_PRIOR';" 2>/dev/null || echo "0")
if [ "${PRIOR_COUNT:-0}" = "0" ]; then
  echo "Seeding baseline historical prior exams into Orthanc PACS..."
  docker exec openrad-xray-sim python xray_machine.py seed-priors || true
fi

echo ""
echo "Small World Rad Lab is ready!"
echo "  Open the app at : http://localhost:8500"
echo "    (Includes Pipeline, Validation Tool + OHIF v3, Embedded Orthanc PACS & Airflow)"
