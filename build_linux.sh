#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m pip install -q pyinstaller
python3 -m PyInstaller --noconfirm --clean --onefile --name "KI_Trainings_Studio" \
  --hidden-import "backend.uninstaller" launcher.py
echo "Fertig: dist/KI_Trainings_Studio"
