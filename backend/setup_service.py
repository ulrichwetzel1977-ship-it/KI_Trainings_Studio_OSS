import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import (
    DEFAULT_OBSIDIAN_VAULT,
    LLAMA_CPP_DIR,
    PROJECT_ROOT,
    SETTINGS_FILE,
    TRAINING_ROOT,
    VENV_DIR,
)

REQUIRED_PACKAGES = [
    "torch",
    "torchvision",
    "transformers",
    "datasets",
    "peft",
    "trl",
    "accelerate",
    "bitsandbytes",
    "huggingface_hub",
    "gguf",
    "onnx",
    "fastapi",
    "uvicorn",
]

TORCH_INDEX_URLS = {
    "cuda_cu124": "https://download.pytorch.org/whl/cu124",
    "intel_xpu": "https://download.pytorch.org/whl/xpu",
    "amd_rocm": "https://download.pytorch.org/whl/rocm6.2",
    "cpu": "https://download.pytorch.org/whl/cpu",
}


def get_current_settings() -> Dict[str, Any]:
    saved: Dict[str, Any] = {}
    if SETTINGS_FILE.exists():
        try:
            saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except Exception:
            saved = {}
    return {
        "training_root": saved.get("training_root") or str(TRAINING_ROOT),
        "venv_dir": saved.get("venv_dir") or str(VENV_DIR),
        "hf_home": saved.get("hf_home") or os.environ.get("HF_HOME", str(TRAINING_ROOT.parent / "ai_cache" / "huggingface")),
        "torch_home": saved.get("torch_home") or os.environ.get("TORCH_HOME", str(TRAINING_ROOT.parent / "ai_cache" / "torch")),
        "pip_cache_dir": saved.get("pip_cache_dir") or os.environ.get("PIP_CACHE_DIR", str(TRAINING_ROOT.parent / "ai_cache" / "pip")),
        "obsidian_vault": saved.get("obsidian_vault") or str(DEFAULT_OBSIDIAN_VAULT),
        "gpu_target": saved.get("gpu_target") or "cuda_cu124",
    }


def save_settings_and_launcher(cfg: Dict[str, Any]) -> Dict[str, Any]:
    clean = {
        "training_root": str(Path(cfg["training_root"].strip())),
        "venv_dir": str(Path(cfg["venv_dir"].strip())),
        "hf_home": str(Path(cfg["hf_home"].strip())),
        "torch_home": str(Path(cfg["torch_home"].strip())),
        "pip_cache_dir": str(Path(cfg["pip_cache_dir"].strip())),
        "obsidian_vault": str(Path(cfg["obsidian_vault"].strip())),
        "gpu_target": cfg.get("gpu_target") or "cuda_cu124",
    }
    SETTINGS_FILE.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")

    # Update start.ps1 so next launch uses the exact configured venv & cache directories
    venv_python = str(Path(clean["venv_dir"]) / "Scripts" / "python.exe")
    start_ps1 = f"""# Startet das KI Trainings-Studio mit der konfigurierten Python-Umgebung
$ErrorActionPreference = "Stop"

$env:HF_HOME = "{clean['hf_home']}"
$env:TORCH_HOME = "{clean['torch_home']}"
$env:PIP_CACHE_DIR = "{clean['pip_cache_dir']}"
$env:KI_TRAINING_ROOT = "{clean['training_root']}"
$env:KI_OBSIDIAN_VAULT = "{clean['obsidian_vault']}"
$env:HF_HUB_DISABLE_XET = "1"
$env:HF_HUB_DOWNLOAD_TIMEOUT = "60"
$env:USE_HUB_KERNELS = "NO"

$VenvPython = "{venv_python}"
if (-not (Test-Path $VenvPython)) {{
    Write-Error "Python-Umgebung nicht gefunden unter $VenvPython"
    exit 1
}}

Write-Host "Starte KI Trainings-Studio auf http://127.0.0.1:8000 (LAN-Status: /status) ..." -ForegroundColor Cyan
& $VenvPython -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
"""
    (PROJECT_ROOT / "start.ps1").write_text(start_ps1, encoding="utf-8")

    # Also generate start.bat (works without Admin & even if PowerShell ExecutionPolicy is locked by IT)
    start_bat = f"""@echo off
setlocal
set "HF_HOME={clean['hf_home']}"
set "TORCH_HOME={clean['torch_home']}"
set "PIP_CACHE_DIR={clean['pip_cache_dir']}"
set "KI_TRAINING_ROOT={clean['training_root']}"
set "KI_OBSIDIAN_VAULT={clean['obsidian_vault']}"
set "HF_HUB_DISABLE_XET=1"
set "HF_HUB_DOWNLOAD_TIMEOUT=60"
set "USE_HUB_KERNELS=NO"

if not exist "{venv_python}" (
    echo Python-Umgebung nicht gefunden unter {venv_python}
    pause
    exit /b 1
)

echo Starte KI Trainings-Studio auf http://127.0.0.1:8000 (LAN-Status: /status) ...
"{venv_python}" -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
"""
    (PROJECT_ROOT / "start.bat").write_text(start_bat, encoding="utf-8")
    return clean


def run_diagnostics() -> Dict[str, Any]:
    cfg = get_current_settings()
    venv_py = Path(cfg["venv_dir"]) / "Scripts" / "python.exe"
    pkg_status = {p: bool(importlib.util.find_spec(p)) for p in REQUIRED_PACKAGES}

    hf_token_ok = False
    try:
        from huggingface_hub import get_token

        hf_token_ok = bool(get_token())
    except Exception:
        pass

    env_vars = {
        "HF_HOME": os.environ.get("HF_HOME", ""),
        "TORCH_HOME": os.environ.get("TORCH_HOME", ""),
        "PIP_CACHE_DIR": os.environ.get("PIP_CACHE_DIR", ""),
        "HF_HUB_DISABLE_XET": os.environ.get("HF_HUB_DISABLE_XET", ""),
        "USE_HUB_KERNELS": os.environ.get("USE_HUB_KERNELS", ""),
    }

    return {
        "settings": cfg,
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "venv_exists": venv_py.exists(),
        "llama_cpp_exists": (LLAMA_CPP_DIR / "convert_hf_to_gguf.py").exists(),
        "ollama_installed": bool(shutil.which("ollama")),
        "git_installed": bool(shutil.which("git")),
        "hf_token_set": hf_token_ok,
        "env_vars": env_vars,
        "packages": pkg_status,
    }


class SetupService:
    """Automates folder creation, Windows env vars, PowerShell policy, .venv creation, PyTorch & HF stack install."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self.state: Dict[str, Any] = {
            "status": "idle",  # idle | running | completed | error
            "step": 0,
            "total_steps": 5,
            "message": "Bereit für automatisches Basis-Setup.",
            "error": None,
            "logs": [],
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.state, logs=list(self.state["logs"][-80:]))

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self.state["logs"].append(f"[{ts}] {msg}")
            self.state["message"] = msg

    def start_setup(self, params: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if self.state["status"] == "running":
                raise RuntimeError("Es läuft bereits ein Basis-Setup.")
            self.state = {
                "status": "running",
                "step": 1,
                "total_steps": 5,
                "message": "Starte Basis-Setup...",
                "error": None,
                "logs": [],
            }

        self._thread = threading.Thread(target=self._run, args=(params,), daemon=True)
        self._thread.start()
        return self.get_status()

    def _run_cmd(self, cmd: List[str], env: Optional[Dict[str, str]] = None, timeout: int = 1200) -> None:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout,
        )
        if proc.returncode != 0:
            err_tail = "\n".join((proc.stderr or proc.stdout or "").splitlines()[-8:])
            raise RuntimeError(f"Befehl fehlgeschlagen ({cmd[0]}): {err_tail}")

    def _run(self, params: Dict[str, Any]) -> None:
        try:
            # Step 1: Save settings.json, start.ps1 & create all folders
            self._log("Schritt 1/5: Speichere Pfade in settings.json & start.ps1 und lege Ordner an...")
            cfg = save_settings_and_launcher(params)
            for key in ("training_root", "hf_home", "torch_home", "pip_cache_dir"):
                Path(cfg[key]).mkdir(parents=True, exist_ok=True)
            t_root = Path(cfg["training_root"])
            for sub in ("trainingsdaten", "adapters", "exports", "bilddaten", "vision_models", "vlm_datasets", "vlm_adapters", "tools"):
                (t_root / sub).mkdir(parents=True, exist_ok=True)

            # Step 2: Set User-level Windows Environment Variables (no Admin required; HKCU only)
            with self._lock:
                self.state["step"] = 2
            self._log("Schritt 2/5: Setze Benutzer-Umgebungsvariablen (ohne Admin-Rechte, HKCU)...")
            env_map = {
                "HF_HOME": cfg["hf_home"],
                "TORCH_HOME": cfg["torch_home"],
                "PIP_CACHE_DIR": cfg["pip_cache_dir"],
                "KI_TRAINING_ROOT": cfg["training_root"],
                "KI_OBSIDIAN_VAULT": cfg["obsidian_vault"],
                "HF_HUB_DISABLE_XET": "1",
                "USE_HUB_KERNELS": "NO",
            }
            setx_ok = True
            for k, v in env_map.items():
                os.environ[k] = v
                try:
                    p = subprocess.run(["setx", k, v], capture_output=True, text=True, timeout=15)
                    if p.returncode != 0:
                        setx_ok = False
                except Exception:
                    setx_ok = False

            # PowerShell ExecutionPolicy only for CurrentUser (graceful skip if locked by IT policy)
            try:
                subprocess.run(
                    [
                        "powershell",
                        "-NoProfile",
                        "-Command",
                        "Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser -Force",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
            except Exception:
                pass

            if setx_ok:
                self._log("Benutzer-Umgebungsvariablen (HKCU) & start.bat / start.ps1 erfolgreich gesetzt (ohne Admin).")
            else:
                self._log(
                    "Hinweis: setx teilweise eingeschränkt – alle Pfade sind aber fest in settings.json & start.bat gespeichert (kein Admin nötig)."
                )

            # Optional HF Token save
            hf_token = (params.get("hf_token") or "").strip()
            if hf_token:
                from huggingface_hub import login

                login(token=hf_token, add_to_git_credential=False)
                self._log("Hugging Face Token gespeichert.")

            # Step 3: Create Python .venv if requested & missing
            with self._lock:
                self.state["step"] = 3
            venv_dir = Path(cfg["venv_dir"])
            venv_py = venv_dir / "Scripts" / "python.exe"
            venv_pip = venv_dir / "Scripts" / "pip.exe"

            if params.get("setup_venv", False) and not venv_py.exists():
                self._log(f"Schritt 3/5: Erstelle isolierte Python-Umgebung unter {venv_dir} ...")
                # Prefer py -3.12 if available, otherwise current Python
                py_launcher = shutil.which("py")
                created = False
                if py_launcher:
                    p = subprocess.run(
                        [py_launcher, "-3.12", "-m", "venv", str(venv_dir)],
                        capture_output=True,
                        text=True,
                        timeout=180,
                    )
                    created = p.returncode == 0
                if not created:
                    self._run_cmd([sys.executable, "-m", "venv", str(venv_dir)], timeout=180)
                self._log(f"Python .venv erfolgreich angelegt: {venv_dir}")
            else:
                self._log(f"Schritt 3/5: Python .venv vorhanden ({venv_dir}).")

            pip_env = dict(os.environ)
            pip_env["PIP_CACHE_DIR"] = cfg["pip_cache_dir"]

            # Step 4: Install PyTorch + Hugging Face stack if requested
            with self._lock:
                self.state["step"] = 4
            if params.get("install_pytorch", False):
                gpu_target = cfg.get("gpu_target", "cuda_cu124")
                idx_url = TORCH_INDEX_URLS.get(gpu_target, TORCH_INDEX_URLS["cuda_cu124"])
                self._log(f"Schritt 4/5: Installiere PyTorch ({gpu_target}) in {venv_dir} (kann einige Minuten dauern)...")
                self._run_cmd(
                    [str(venv_pip), "install", "torch", "torchvision", "torchaudio", "--index-url", idx_url],
                    env=pip_env,
                    timeout=1800,
                )
                self._log("PyTorch erfolgreich installiert.")

            if params.get("install_hf_stack", False):
                self._log("Schritt 4/5: Installiere Hugging Face, QLoRA, GGUF, ONNX & Web-UI Pakete...")
                pkgs = [
                    "transformers",
                    "datasets",
                    "peft",
                    "trl",
                    "accelerate",
                    "bitsandbytes",
                    "huggingface_hub",
                    "gguf",
                    "sentencepiece",
                    "protobuf",
                    "onnx",
                    "onnxscript",
                    "fastapi",
                    "uvicorn[standard]",
                    "python-multipart",
                    "pyyaml",
                    "psutil",
                ]
                self._run_cmd([str(venv_pip), "install", *pkgs], env=pip_env, timeout=1800)
                self._log("Alle Hugging Face & KI-Pakete installiert.")
            elif not params.get("install_pytorch", False):
                self._log("Schritt 4/5: Paket-Installation übersprungen (nicht angehakt).")

            # Step 5: Ensure llama.cpp GGUF converter if requested
            with self._lock:
                self.state["step"] = 5
            llama_dir = t_root / "tools" / "llama.cpp"
            if params.get("install_gguf_converter", False) and not (llama_dir / "convert_hf_to_gguf.py").exists():
                if not shutil.which("git"):
                    self._log("Hinweis: git nicht gefunden – GGUF-Konverter übersprungen.")
                else:
                    self._log(f"Schritt 5/5: Lade llama.cpp GGUF-Konverter nach {llama_dir} ...")
                    self._run_cmd(
                        [
                            "git",
                            "clone",
                            "--depth",
                            "1",
                            "--filter=blob:none",
                            "--sparse",
                            "https://github.com/ggml-org/llama.cpp.git",
                            str(llama_dir),
                        ],
                        timeout=180,
                    )
                    subprocess.run(
                        ["git", "sparse-checkout", "set", "--no-cone", "/convert_hf_to_gguf.py", "/conversion/", "/gguf-py/"],
                        cwd=str(llama_dir),
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    self._log("llama.cpp GGUF-Konverter bereit.")
            else:
                self._log("Schritt 5/5: Basis-Setup abgeschlossen!")

            with self._lock:
                self.state["status"] = "completed"
                self.state["message"] = "Basis-Setup erfolgreich abgeschlossen! (Bei Pfadänderungen start.ps1 einmal neu starten.)"
        except Exception as e:
            self._log(f"Setup-Fehler: {e}")
            with self._lock:
                self.state["status"] = "error"
                self.state["error"] = str(e)


setup_service = SetupService()
