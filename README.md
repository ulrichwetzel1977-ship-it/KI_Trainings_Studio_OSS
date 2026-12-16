# KI Trainings-Studio (Open Source Edition)

**Local & Multi-GPU Fine-Tuning Studio for LLMs and Vision Models — built with TypeScript (React), Rust (Axum), and Python (PyTorch / Transformers / TRL / PEFT).**

**Deutsch / English:** The entire web UI and mobile status page support instant language switching (**DE / EN**) via editable JSON files in `locales/`.

---

## Highlights / Funktionen

- **Hybrid Enterprise Architecture:**
  - **TypeScript + React + Vite UI (`frontend-ts/`):** Modern, responsive studio interface with live hardware telemetry, inline contextual help, and full **DE / EN** localization (`locales/de.json`, `locales/en.json`).
  - **Rust Control-Plane (`backend-rust/`):** Fast, memory-safe Axum server on port `8000` handling UI delivery, high-speed JSONL dataset search/merge, Obsidian vault scanning, local document previews (`.md`, `.txt`, `.docx`, `.pdf`, `.csv`, `.json`), hardware telemetry, LAN read-only guard (`/status`), and audit logging.
  - **Python ML-Worker (`backend/`):** Internal worker on `127.0.0.1:8001` dedicated to PyTorch QLoRA/LoRA fine-tuning, Hugging Face Model Hub downloads, side-by-side chat evaluation, multimodal VLM & image classification training, and model export.
- **Knowledge Sources & Dataset Inspector:**
  - **Obsidian OKF Vault Scanner** with multi-facet filtering and live document preview.
  - **AI Topic Research & Local Document Grounding** with customizable task mixes.
  - **High-Speed Dataset Inspector** with full-text search, inline editing, AI translation, and direct `.jsonl` combiner (deduplication + shuffle).
- **Model Hub & Local Cache:**
  - Quick-filter across 10 official providers (Google, Qwen, NVIDIA, Meta, Mistral, DeepSeek, Microsoft, HuggingFaceTB, IBM Granite, Cohere).
  - Automatic hardware compatibility filter based on local GPU VRAM.
- **QLoRA Training & Multi-Target Export:**
  - Supports **NVIDIA CUDA**, **AMD ROCm / DirectML**, **Intel Arc / Core Ultra XPU**, **Apple Silicon MPS**, and **Remote Multi-GPU Nodes**.
  - Live loss curve, ETA, power/cost meter, auto-checkpoints with pause/resume, and Google Colab notebook export.
  - Export trained adapters to **GGUF (`Q4_K_M`, `Q4_0`, `Q8_0`, `BF16` for Ollama / LM Studio)**, **OpenVINO (Intel NPU / CPU / GPU)**, and **Apple MLX**.
- **Vision & Multimodal VLM Training:**
  - Annotate photos with AI-generated drafts, fine-tune VLMs via QLoRA, or train ResNet/ConvNeXt/ViT classifiers with ONNX export.
- **100 % Non-Admin & Privacy-First:**
  - Runs completely in user scope on Windows, Linux, and macOS — no telemetry, no proprietary auto-updater, no cloud lock-in.

---

## Quick Start

### Prerequisites
- **Node.js 20+** (to build `frontend-ts/`)
- **Rust / Cargo** (to build `backend-rust/`)
- **Python 3.10–3.12** (for the PyTorch ML-Worker)

### 1. Build TypeScript UI & Rust Control-Plane
```bash
# Build TypeScript UI
cd frontend-ts
npm install
npm run build

# Build Rust Control-Plane
cd ../backend-rust
cargo build --release
```

### 2. Start the Studio
- **Windows (PowerShell):**
  ```powershell
  .\start.ps1
  ```
- **Linux:**
  ```bash
  chmod +x start_linux.sh
  ./start_linux.sh
  ```
- **macOS (Apple Silicon):**
  ```bash
  chmod +x start_macos.command
  ./start_macos.command
  ```

Open **`http://127.0.0.1:8000`** in your browser (or **`http://<LAN-IP>:8000/status`** from your phone for the read-only live status page).

### 3. Build Windows Portable EXE & Setup Installer (Optional)
```powershell
.\build_installer.ps1
```

---

## Customizing Translations (`locales/`)
Language files live in `locales/de.json` and `locales/en.json` and are loaded live at runtime via `/api/locales`. You can edit existing keys or drop in new `<lang>.json` files without recompiling.

---

## License
Licensed under the **MIT License** — see [LICENSE](LICENSE).
