#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
export USE_HUB_KERNELS=NO
export NO_PROXY="127.0.0.1,localhost,::1"
export no_proxy="127.0.0.1,localhost,::1"
export KI_PROJECT_ROOT="$(pwd)"
export KI_RUST_PORT="${KI_RUST_PORT:-8000}"
export KI_RUST_BIND="0.0.0.0:${KI_RUST_PORT}"
export KI_ML_WORKER_URL="http://127.0.0.1:8001"
export KI_PUBLIC_PORT="${KI_RUST_PORT}"

# 1. Python 3 & .venv pruefen
if ! command -v python3 >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    echo "[Setup] Installiere Python 3.12 ueber Homebrew..."
    brew install python@3.12
  else
    echo "Fehler: python3 nicht gefunden. Bitte Python 3.12 (https://www.python.org/downloads/) oder Homebrew installieren." >&2
    exit 1
  fi
fi
if [ ! -d ".venv" ]; then
  echo "[Setup] Erstelle lokale Python-Umgebung (.venv) fuer macOS (Apple Silicon MPS) ohne Admin-Rechte..."
  python3 -m venv .venv
  .venv/bin/pip install -U pip wheel
  .venv/bin/pip install -r requirements-bootstrap.txt
  .venv/bin/pip install torch torchvision transformers datasets peft trl accelerate safetensors huggingface_hub mlx-lm
fi

# 2. TypeScript UI pruefen & bauen
if [ ! -f "frontend-ts/dist/index.html" ]; then
  if ! command -v npm >/dev/null 2>&1; then
    if command -v brew >/dev/null 2>&1; then
      echo "[Setup] Installiere Node.js LTS ueber Homebrew..."
      brew install node
    else
      echo "[Setup] Node.js / npm nicht gefunden -> installiere ueber nvm (ohne Admin-Rechte)..."
      curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash
      export NVM_DIR="$HOME/.nvm"
      # shellcheck disable=SC1091
      [ -s "$NVM_DIR/nvm.sh" ] && . "$NVM_DIR/nvm.sh"
      nvm install --lts
    fi
  fi
  echo "[Build] Baue TypeScript UI (frontend-ts/dist)..."
  (cd frontend-ts && ([ -d node_modules ] || npm ci || npm install) && npm run build)
fi

# 3. Rust Control-Plane pruefen & bauen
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
(sleep 3 && open "http://127.0.0.1:${KI_RUST_PORT}") &
"$RUST_BIN"
