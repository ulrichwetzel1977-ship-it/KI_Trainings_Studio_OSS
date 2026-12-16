#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
export USE_HUB_KERNELS=NO
export KI_PROJECT_ROOT="$(pwd)"
export KI_RUST_PORT="${KI_RUST_PORT:-8000}"
export KI_RUST_BIND="0.0.0.0:${KI_RUST_PORT}"
export KI_ML_WORKER_URL="http://127.0.0.1:8001"
export KI_PUBLIC_PORT="${KI_RUST_PORT}"

if [ ! -d ".venv" ]; then
  echo "Erstelle lokale Python-Umgebung (.venv) fuer macOS (Apple Silicon MPS) ohne Admin-Rechte..."
  python3 -m venv .venv
  .venv/bin/pip install -U pip wheel
  .venv/bin/pip install -r requirements-bootstrap.txt
  .venv/bin/pip install torch torchvision transformers datasets peft trl accelerate safetensors huggingface_hub mlx-lm
fi

RUST_BIN="./ki-control-plane"
[ -x "$RUST_BIN" ] || RUST_BIN="./backend-rust/target/release/ki-control-plane"
if [ ! -x "$RUST_BIN" ]; then
  echo "Baue Rust Control-Plane..."
  (cd backend-rust && cargo build --release)
fi

.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8001 &
WORKER_PID=$!
trap 'kill "$WORKER_PID" 2>/dev/null || true' EXIT

echo "Starte KI Trainings-Studio (Rust + TypeScript) auf http://127.0.0.1:${KI_RUST_PORT} ..."
(sleep 3 && open "http://127.0.0.1:${KI_RUST_PORT}") &
"$RUST_BIN"
