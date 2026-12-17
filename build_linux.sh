#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"

# 1. Node/npm & TypeScript UI
if ! command -v npm >/dev/null 2>&1; then
  echo "[Setup] Installiere Node.js LTS ueber nvm..."
  curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash
  export NVM_DIR="$HOME/.nvm"
  [ -s "$NVM_DIR/nvm.sh" ] && . "$NVM_DIR/nvm.sh"
  nvm install --lts
fi
(cd frontend-ts && ([ -d node_modules ] || npm ci || npm install) && npm run build)

# 2. Rust/Cargo & Control-Plane
if ! command -v cargo >/dev/null 2>&1; then
  echo "[Setup] Installiere Rust (rustup)..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  export PATH="$HOME/.cargo/bin:$PATH"
fi
(cd backend-rust && cargo build --release)

# 3. Python Launcher Binary
python3 -m pip install -q pyinstaller pystray pillow
python3 -m PyInstaller --noconfirm --clean --onefile --name "KI_Trainings_Studio" \
  --add-data "frontend-ts/public/icon_256.png:." \
  --hidden-import "backend.uninstaller" --hidden-import pystray --hidden-import PIL launcher.py
cp -f backend-rust/target/release/ki-control-plane dist/ki-control-plane
echo "Fertig: dist/KI_Trainings_Studio + dist/ki-control-plane"
