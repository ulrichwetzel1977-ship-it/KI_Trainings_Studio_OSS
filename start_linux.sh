#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
export USE_HUB_KERNELS=NO
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NO_PROXY="127.0.0.1,localhost,::1"
export no_proxy="127.0.0.1,localhost,::1"
export KI_PROJECT_ROOT="$(pwd)"
export KI_RUST_PORT="${KI_RUST_PORT:-8000}"
export KI_RUST_BIND="0.0.0.0:${KI_RUST_PORT}"
export KI_ML_WORKER_URL="http://127.0.0.1:8001"
export KI_PUBLIC_PORT="${KI_RUST_PORT}"

# 1. Python 3 & .venv pruefen
if ! command -v python3 >/dev/null 2>&1; then
  echo "Fehler: python3 nicht gefunden. Bitte installieren (z. B. sudo apt install python3 python3-venv python3-pip)." >&2
  exit 1
fi
if [ ! -d ".venv" ]; then
  echo "[Setup] Erstelle lokale Python-Umgebung (.venv) ohne Root-Rechte..."
  python3 -m venv .venv
  .venv/bin/pip install -U pip wheel
  .venv/bin/pip install -r requirements-bootstrap.txt
  if command -v nvidia-smi >/dev/null 2>&1; then
    .venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    .venv/bin/pip install bitsandbytes || true
  elif command -v rocm-smi >/dev/null 2>&1 || [ -d "/opt/rocm" ]; then
    .venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.2
  else
    .venv/bin/pip install torch torchvision
  fi
  .venv/bin/pip install transformers datasets peft trl accelerate safetensors huggingface_hub
fi

# 2. TypeScript UI pruefen & bauen (falls noch nicht gebaut)
if [ ! -f "frontend-ts/dist/index.html" ]; then
  if ! command -v npm >/dev/null 2>&1; then
    echo "[Setup] Node.js / npm nicht gefunden -> installiere Node.js LTS ueber nvm (ohne Root-Rechte)..."
    curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash
    export NVM_DIR="$HOME/.nvm"
    # shellcheck disable=SC1091
    [ -s "$NVM_DIR/nvm.sh" ] && . "$NVM_DIR/nvm.sh"
    nvm install --lts
  fi
  echo "[Build] Baue TypeScript UI (frontend-ts/dist)..."
  (cd frontend-ts && ([ -d node_modules ] || npm ci || npm install) && npm run build)
fi

# 3. Rust Control-Plane pruefen & bauen (falls noch nicht gebaut)
RUST_BIN="./ki-control-plane"
[ -x "$RUST_BIN" ] || RUST_BIN="./backend-rust/target/release/ki-control-plane"
if [ ! -x "$RUST_BIN" ]; then
  if ! command -v cargo >/dev/null 2>&1; then
    echo "[Setup] Rust / Cargo nicht gefunden -> installiere Rust (rustup) im Benutzerkonto..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    export PATH="$HOME/.cargo/bin:$PATH"
  fi
  echo "[Build] Baue Rust Control-Plane..."
  (cd backend-rust && cargo build --release)
  RUST_BIN="./backend-rust/target/release/ki-control-plane"
fi

.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8001 &
WORKER_PID=$!
trap 'kill "$WORKER_PID" 2>/dev/null || true' EXIT

echo "Starte KI Trainings-Studio (Rust + TypeScript) auf http://127.0.0.1:${KI_RUST_PORT} ..."
(sleep 3 && (xdg-open "http://127.0.0.1:${KI_RUST_PORT}" >/dev/null 2>&1 || true)) &
"$RUST_BIN"
