# KI Trainings-Studio (Open Source Edition)

**Lokales & Multi-GPU Fine-Tuning-Studio für LLMs und Vision-Modelle — gebaut mit TypeScript (React), Rust (Axum) und Python (PyTorch / Transformers / TRL / PEFT).**  
**Local & Multi-GPU Fine-Tuning Studio for LLMs and Vision Models — built with TypeScript (React), Rust (Axum), and Python (PyTorch / Transformers / TRL / PEFT).**

- **Zweisprachig / Bilingual:** Komplette Oberfläche & mobile Statusseite (`/status`) in **Deutsch (DE)** und **Englisch (EN)** über editierbare Dateien in `locales/`.
- **100 % ohne Admin-Rechte / Non-Admin:** Läuft im Benutzerkonto auf **Windows, Linux und macOS** — ohne Telemetrie, ohne proprietären Auto-Updater, unter **MIT-Lizenz**.

---

## 🚀 Schnellstart (Vollautomatisch — Empfohlen) / Quick Start (Automatic)

Die Start- und Build-Skripte prüfen automatisch, ob **Python 3.12**, **`.venv`**, **Node.js (`npm`)** und **Rust (`cargo`)** vorhanden sind. **Fehlende Komponenten werden automatisch im Benutzerkonto (ohne Administratorrechte) nachgeladen, installiert und gebaut.**

### Windows (PowerShell)
Falls PowerShell Skripte standardmäßig blockiert, einmalig für dein Benutzerkonto erlauben:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```
Danach einfach starten:
```powershell
.\start.ps1
```
*(Prüft automatisch Python 3.12, `.venv`, Node.js/npm, Rust/Cargo, baut bei Bedarf UI & Rust-Server und öffnet `http://127.0.0.1:8000` im Browser.)*

### Linux
```bash
chmod +x start_linux.sh
./start_linux.sh
```

### macOS (Apple Silicon)
```bash
chmod +x start_macos.command
./start_macos.command
```

> **Nach dem Start:** Öffne **`http://127.0.0.1:8000`** im Browser (und optional **`http://<LAN-IP>:8000/status`** am Handy als Nur-Lese-Statusseite).  
> Unter **Einstellungen & Setup** kannst du jederzeit GPU-Pakete (NVIDIA CUDA, AMD ROCm/DirectML, Intel XPU, Apple MPS) sowie `llama.cpp` per Klick nachinstallieren.

---

## 🛠️ Voraussetzungen manuell einrichten / Manual Prerequisites Setup

Falls du die Werkzeuge lieber vorab manuell installieren möchtest (oder auf einem System ohne `winget` arbeitest):

### 1. Python 3.10 – 3.12 (für den PyTorch ML-Worker)
- **Windows (ohne Admin):**
  ```powershell
  winget install --id Python.Python.3.12 -e --scope user
  ```
  *Alternativ:* Installer von [python.org/downloads](https://www.python.org/downloads/) laden (Haken bei **„Add python.exe to PATH“** setzen).
- **Linux (Ubuntu / Debian):**
  ```bash
  sudo apt update && sudo apt install -y python3 python3-venv python3-pip
  ```
- **macOS:**
  ```bash
  brew install python@3.12
  ```
- **Prüfen:** `python --version` (bzw. `python3 --version`) → sollte `3.10.x` bis `3.12.x` anzeigen.

### 2. Node.js LTS & `npm` (für die TypeScript / React UI)
- **Windows (ohne Admin):**
  ```powershell
  winget install --id OpenJS.NodeJS.LTS -e --scope user
  ```
  *Alternativ:* LTS-Installer von [nodejs.org](https://nodejs.org/).
- **Linux (ohne Root über `nvm`):**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash
  source ~/.nvm/nvm.sh
  nvm install --lts
  ```
- **macOS:**
  ```bash
  brew install node
  ```
- **Prüfen:** `node -v && npm -v` (empfohlen: Node.js 20+ oder 22 LTS).

### 3. Rust & `cargo` (für den schnellen Rust Control-Plane Server)
- **Windows (ohne Admin):**
  - Offiziellen Installer [rustup.rs](https://rustup.rs/) herunterladen (`rustup-init.exe`) und mit Standard-Optionen (`1`) installieren.
  - *Hinweis für Windows-C++-Linker:* Falls beim ersten `cargo build` der MSVC-Linker (`link.exe`) fehlt, installiere die kostenlosen [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) mit der Workload **„Desktopentwicklung mit C++“**.
- **Linux & macOS (ohne Root):**
  ```bash
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
  source "$HOME/.cargo/env"
  ```
- **Prüfen:** `cargo --version && rustc --version`

---

## 📦 Manuell bauen & Windows Setup-EXE erstellen / Manual Build & Installer

### Einzelkomponenten manuell bauen
```bash
# 1. TypeScript UI bauen
cd frontend-ts
npm install
npm run build

# 2. Rust Control-Plane bauen
cd ../backend-rust
cargo build --release
```

### Eigenständige EXE & 1-Datei-Setup-Installer bauen (prüft & lädt fehlende Tools automatisch)
- **Windows (erstellt `dist\KI_Trainings_Studio.exe` & `dist\KI_Trainings_Studio_Setup-1.0.0.exe`):**
  ```powershell
  .\build_installer.ps1
  ```
- **Linux:**
  ```bash
  chmod +x build_linux.sh && ./build_linux.sh
  ```
- **macOS:**
  ```bash
  chmod +x build_macos.sh && ./build_macos.sh
  ```

---

## ✨ Funktionen / Highlights

- **Hybrid-Architektur (`TypeScript + Rust + Python`):**
  - **TypeScript + React + Vite UI (`frontend-ts/`):** Moderne Oberfläche mit Live-Hardware-Telemetrie, kontextbasierter Hilfe (`ⓘ`) und kompletter **DE / EN**-Übersetzung (`locales/de.json`, `locales/en.json`).
  - **Rust Control-Plane (`backend-rust/`):** Schneller Axum-Server auf Port `8000` für UI-Auslieferung, blitzschnelle JSONL-Suche/Kombination, Obsidian-Vault-Scanner, Dokumenten-Vorschau (`.md`, `.txt`, `.docx`, `.pdf`, `.csv`, `.json`), Hardware-Monitoring, LAN-Read-Only-Schutz (`/status`) und Audit-Log.
  - **Python ML-Worker (`backend/`):** Interner Worker auf `127.0.0.1:8001` für PyTorch QLoRA/LoRA-Training, Hugging Face Model Hub, Vorher-Nachher-Chat, VLM- & Bildklassifikations-Training sowie Exporte.
- **Wissensquellen & Datensatz-Inspektor:** Obsidian-OKF-Scanner mit Facettenfiltern & Vorschau, KI-Themen-Recherche inkl. eigener Dokumente, anpassbare Aufgabenmixe, JSONL-Kombinierer (Deduplizierung + Shuffle) und KI-Übersetzer.
- **Modell-Hub & Hardware-Filter:** 10 offizielle KI-Anbieter + automatischer VRAM-Kompatibilitätsfilter + lokaler Cache-Manager.
- **QLoRA-Training & Exporte:** NVIDIA CUDA, AMD ROCm/DirectML, Intel XPU, Apple MPS und Remote-Multi-GPU-Nodes; Exporte nach **GGUF (`Q4_K_M`, `Q4_0`, `Q8_0`, `BF16` für Ollama / LM Studio)**, **OpenVINO (Intel NPU / CPU / GPU)** und **Apple MLX**.

---

## 🌐 Übersetzungen anpassen (`locales/`)
Die Sprachdateien liegen unter `locales/de.json` und `locales/en.json` und werden zur Laufzeit über `/api/locales` geladen. Du kannst Texte direkt anpassen oder neue Sprachdateien (z. B. `fr.json`) hinzufügen, ohne neu zu kompilieren.

---

## 📄 Lizenz / License
Veröffentlicht unter der **MIT-Lizenz** — siehe [LICENSE](LICENSE).
