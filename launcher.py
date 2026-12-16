"""
KI Trainings-Studio - Zero-Prerequisite Portable Desktop App Launcher & Bootstrapper
(100 % ohne Administratorrechte auf jedem Windows 10/11 PC)

Ablauf beim Doppelklick:
1. Prueft, ob eine .venv vorhanden ist (aus settings.json oder lokal im Programmordner).
2. Falls auf einem frischen PC noch KEIN Python installiert ist:
   - Zeigt ein kleines Statusfenster.
   - Installiert Python 3.12 (64-Bit) automatisch im Benutzerkonto (ohne Adminrechte)
     per winget (--scope user) oder offiziellem python.org User-Installer.
3. Legt die isolierte .venv an und installiert automatisch die Web-UI- & Update-Basispakete.
4. Startet den FastAPI-Server unsichtbar im Hintergrund und oeffnet das Studio im eigenen
   Desktop-App-Fenster (Edge/Chrome --app Modus). Beim Schliessen des Fensters wird der Server sauber beendet.
"""

import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Callable, List, Optional

from backend.uninstaller import register_windows_uninstall, run_uninstall

HOST = "127.0.0.1"
BIND_HOST = "0.0.0.0"
PORT = 8000
ML_WORKER_PORT = 8001
URL = f"http://{HOST}:{PORT}"

PYTHON_312_INSTALLER_URL = "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe"

BOOTSTRAP_PACKAGES = [
    "fastapi",
    "uvicorn[standard]",
    "pyyaml",
    "psutil",
    "python-multipart",
    "requests",
]

AI_TRAINING_PACKAGES = [
    "transformers",
    "datasets",
    "peft",
    "trl",
    "accelerate",
    "huggingface_hub",
    "gguf",
    "onnx",
    "safetensors",
    "sentencepiece",
    "protobuf",
]


def _detect_gpu_torch_target() -> tuple[str, str, Optional[str]]:
    """Detect GPU vendor & PyTorch wheel index: (vendor, label, index_url_or_None)."""
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    sys_name = platform.system()

    if sys_name == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        return ("apple", "Apple Silicon (MPS)", None)

    if shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5, creationflags=creationflags,
            )
            if r.returncode == 0 and r.stdout.strip():
                return ("nvidia", "NVIDIA CUDA (cu124)", "https://download.pytorch.org/whl/cu124")
        except Exception:
            pass

    if sys_name == "Windows":
        try:
            r = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join '; '"],
                capture_output=True, text=True, timeout=8, creationflags=creationflags,
            )
            names = (r.stdout or "").lower()
            if any(k in names for k in ("nvidia", "geforce", "rtx", "quadro")):
                return ("nvidia", "NVIDIA CUDA (cu124)", "https://download.pytorch.org/whl/cu124")
            if "radeon" in names or "amd" in names:
                return ("amd", "AMD Radeon (Windows)", None)
            if "intel" in names and any(k in names for k in ("arc", "xe", "ultra")):
                return ("intel", "Intel Arc / Core Ultra (XPU)", "https://download.pytorch.org/whl/xpu")
        except Exception:
            pass
    elif sys_name == "Linux":
        if shutil.which("rocm-smi") or Path("/opt/rocm").exists():
            return ("amd", "AMD ROCm 6.2", "https://download.pytorch.org/whl/rocm6.2")
        try:
            out = subprocess.check_output(["lspci"], stderr=subprocess.DEVNULL, text=True, timeout=4).lower()
            if "nvidia" in out:
                return ("nvidia", "NVIDIA CUDA (cu124)", "https://download.pytorch.org/whl/cu124")
            if "amd" in out or "radeon" in out:
                return ("amd", "AMD ROCm 6.2", "https://download.pytorch.org/whl/rocm6.2")
            if "intel" in out and "arc" in out:
                return ("intel", "Intel Arc / Core Ultra (XPU)", "https://download.pytorch.org/whl/xpu")
        except Exception:
            pass

    return ("cpu", "CPU", "https://download.pytorch.org/whl/cpu")


def get_app_root() -> Path:
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        # Entwickler-Start direkt aus dist\ : Projektwurzel (mit backend/) im Elternordner nutzen
        if not (exe_dir / "backend").exists() and (exe_dir.parent / "backend").exists():
            return exe_dir.parent
        return exe_dir
    return Path(__file__).resolve().parent


def load_settings(app_root: Path) -> dict:
    sf = app_root / "settings.json"
    if sf.exists():
        try:
            data = json.loads(sf.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def _find_python_312_executable() -> Optional[List[str]]:
    # 1. Check standard User-Scope Python 3.12 installation paths first (no PATH refresh needed!)
    local_app = os.environ.get("LOCALAPPDATA", "")
    user_candidates = [
        Path(local_app) / "Programs" / "Python" / "Python312" / "python.exe",
        Path.home() / "AppData" / "Local" / "Programs" / "Python" / "Python312" / "python.exe",
    ]
    for cand in user_candidates:
        if cand.exists():
            return [str(cand)]

    # 2. Check Windows py launcher for 3.12
    py_launcher = shutil.which("py")
    if py_launcher:
        p = subprocess.run(
            [py_launcher, "-3.12", "--version"],
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if p.returncode == 0:
            return [py_launcher, "-3.12"]

    # 3. Fallback: any python 3.10-3.12 in PATH
    py = shutil.which("python")
    if py:
        p = subprocess.run(
            [py, "-c", "import sys; assert (3,10) <= sys.version_info[:2] <= (3,12)"],
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if p.returncode == 0:
            return [py]

    if not getattr(sys, "frozen", False):
        return [sys.executable]
    return None


def _install_python_312_user_scope(status_cb: Callable[[str], None]) -> List[str]:
    """Install Python 3.12 (64-bit) strictly in user scope without Administrator rights."""
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

    # Strategy A: winget (--scope user, no admin)
    winget = shutil.which("winget")
    if winget:
        status_cb("Installiere Python 3.12 im Benutzerkonto per winget (ohne Adminrechte)...")
        proc = subprocess.run(
            [
                winget,
                "install",
                "--id",
                "Python.Python.3.12",
                "-e",
                "--scope",
                "user",
                "--accept-source-agreements",
                "--accept-package-agreements",
                "--silent",
            ],
            capture_output=True,
            text=True,
            creationflags=creationflags,
            timeout=600,
        )
        found = _find_python_312_executable()
        if proc.returncode == 0 and found:
            return found

    # Strategy B: Official python.org user installer (/quiet InstallAllUsers=0, no admin)
    status_cb("Lade offiziellen Python 3.12 Installer von python.org herunter...")
    tmp_dir = Path(tempfile.mkdtemp(prefix="ki-py312-"))
    installer = tmp_dir / "python-3.12.10-amd64.exe"
    try:
        urllib.request.urlretrieve(PYTHON_312_INSTALLER_URL, str(installer))
        status_cb("Installiere Python 3.12 im Benutzerkonto (ohne Adminrechte, ca. 1 Min.)...")
        target_dir = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Programs" / "Python" / "Python312"
        proc = subprocess.run(
            [
                str(installer),
                "/quiet",
                "InstallAllUsers=0",
                f"TargetDir={target_dir}",
                "PrependPath=1",
                "Include_test=0",
                "Include_launcher=0",
            ],
            capture_output=True,
            creationflags=creationflags,
            timeout=600,
        )
        py_exe = target_dir / "python.exe"
        if proc.returncode == 0 and py_exe.exists():
            return [str(py_exe)]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    found = _find_python_312_executable()
    if found:
        return found
    raise RuntimeError(
        "Python 3.12 konnte nicht automatisch installiert werden. "
        "Bitte einmalig manuell von https://www.python.org/downloads/ installieren."
    )


def resolve_venv_dir(app_root: Path, settings: dict) -> Path:
    if settings.get("venv_dir"):
        return Path(settings["venv_dir"])
    local_venv = app_root / ".venv"
    if (local_venv / "Scripts" / "python.exe").exists():
        return local_venv
    training_root = Path(
        settings.get("training_root")
        or os.environ.get("KI_TRAINING_ROOT")
        or (Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "KI_Trainings_Studio" / "training")
    )
    shared_venv = training_root / ".venv"
    if (shared_venv / "Scripts" / "python.exe").exists():
        return shared_venv
    return local_venv


def ensure_bootstrap_venv(
    app_root: Path, settings: dict, status_cb: Callable[[str], None], install_ai: bool = False
) -> Path:
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    venv_dir = resolve_venv_dir(app_root, settings)
    venv_py = venv_dir / "Scripts" / "python.exe"
    venv_pip = venv_dir / "Scripts" / "pip.exe"

    if not venv_py.exists():
        base_py = _find_python_312_executable()
        if not base_py:
            base_py = _install_python_312_user_scope(status_cb)

        status_cb(f"Erstelle isolierte Python-Umgebung unter {venv_dir} ...")
        if venv_dir.exists():
            shutil.rmtree(venv_dir, ignore_errors=True)
        venv_dir.parent.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            [*base_py, "-m", "venv", str(venv_dir)],
            capture_output=True,
            text=True,
            creationflags=creationflags,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Python-Umgebung (.venv) konnte nicht erstellt werden (Exit {res.returncode}):\n"
                f"{(res.stderr or res.stdout or '').strip()}"
            )

        status_cb("Lade Basis-Pakete für die Web-UI...")
        subprocess.run(
            [str(venv_pip), "install", "--quiet", *BOOTSTRAP_PACKAGES],
            check=True,
            creationflags=creationflags,
        )
        if (app_root / "pyproject.toml").exists():
            subprocess.run(
                [str(venv_pip), "install", "--quiet", "-e", str(app_root), "--no-build-isolation", "--no-deps"],
                capture_output=True,
                creationflags=creationflags,
            )
    else:
        chk = subprocess.run(
            [str(venv_py), "-c", "import fastapi, uvicorn, yaml, psutil"],
            capture_output=True,
            creationflags=creationflags,
        )
        if chk.returncode != 0:
            status_cb("Ergänze fehlende Basis-Pakete...")
            subprocess.run(
                [str(venv_pip), "install", "--quiet", *BOOTSTRAP_PACKAGES],
                check=True,
                creationflags=creationflags,
            )

    if install_ai:
        chk_ai = subprocess.run(
            [str(venv_py), "-c", "import torch, transformers, peft, trl, datasets"],
            capture_output=True,
            creationflags=creationflags,
        )
        if chk_ai.returncode != 0:
            vendor, label, index_url = _detect_gpu_torch_target()
            status_cb(f"Installiere PyTorch für {label} (kann 2–5 Min. dauern)...")
            torch_cmd = [str(venv_pip), "install", "--quiet", "torch", "torchvision", "torchaudio"]
            if index_url:
                torch_cmd += ["--index-url", index_url]
            subprocess.run(torch_cmd, check=True, creationflags=creationflags)
            status_cb("Installiere KI-Trainingspakete (Transformers, TRL, PEFT, Datasets, GGUF)...")
            subprocess.run(
                [str(venv_pip), "install", "--quiet", *AI_TRAINING_PACKAGES],
                check=True,
                creationflags=creationflags,
            )
            if vendor == "nvidia":
                status_cb("Installiere 4-Bit QLoRA Support (bitsandbytes)...")
                subprocess.run(
                    [str(venv_pip), "install", "--quiet", "bitsandbytes"],
                    capture_output=True,
                    creationflags=creationflags,
                )
            elif vendor == "amd" and platform.system() == "Windows":
                status_cb("Prüfe AMD DirectML Support (Windows)...")
                subprocess.run(
                    [str(venv_pip), "install", "--quiet", "torch-directml"],
                    capture_output=True,
                    creationflags=creationflags,
                )
        marker = app_root / ".pending_ai_setup"
        marker.unlink(missing_ok=True)

    return venv_py


def _is_port_free(port: int, host: str = "0.0.0.0") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def pick_free_port(preferred: int, exclude: set[int] | None = None, host: str = "0.0.0.0") -> int:
    excl = exclude or set()
    candidates = [preferred, preferred + 80, preferred + 88, preferred + 90, preferred + 100]
    for p in candidates:
        if p not in excl and _is_port_free(p, host=host):
            return p
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def find_rust_control_plane(app_root: Path) -> Optional[Path]:
    bin_name = "ki-control-plane.exe" if os.name == "nt" else "ki-control-plane"
    candidates = [
        app_root / bin_name,
        app_root / "bin" / bin_name,
        app_root / "backend-rust" / "target" / "release" / bin_name,
        Path(sys.executable).resolve().parent / bin_name,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def wait_for_server(
    url: str,
    rust_proc: subprocess.Popen,
    rust_log: Path,
    timeout_sec: float = 35.0,
) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + timeout_sec
    last_err = ""
    while time.time() < deadline:
        rc = rust_proc.poll()
        if rc is not None:
            tail = ""
            try:
                tail = rust_log.read_text(encoding="utf-8", errors="replace").strip()[-800:]
            except Exception:
                pass
            raise RuntimeError(
                f"Rust Control-Plane wurde unerwartet beendet (Exit-Code {rc}).\n"
                f"Log: {rust_log}\n{tail}"
            )
        try:
            with opener.open(f"{url}/api/control-plane/health?fast=1", timeout=4.0) as resp:
                if resp.status == 200:
                    return True
        except Exception as exc:
            last_err = str(exc)
            time.sleep(0.35)
    if last_err:
        raise RuntimeError(
            f"Rust Control-Plane antwortet nicht auf {url} ({last_err}).\n"
            f"Log: {rust_log}"
        )
    return False


def find_app_browser() -> str:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    return shutil.which("msedge") or shutil.which("chrome") or ""


def run_with_optional_splash(app_root: Path, settings: dict, install_ai: bool = False) -> Path:
    venv_dir = resolve_venv_dir(app_root, settings)
    venv_py = venv_dir / "Scripts" / "python.exe"
    if venv_py.exists() and not install_ai:
        # Fast path: venv already exists, check silently
        return ensure_bootstrap_venv(app_root, settings, lambda _m: None, install_ai=False)

    # First-run path: show a sleek non-blocking splash window while Python/.venv is set up
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.title("KI Trainings-Studio · Erststart-Setup")
        root.geometry("480x150")
        root.resizable(False, False)
        root.configure(bg="#0b0f17")
        root.attributes("-topmost", True)

        lbl_title = tk.Label(
            root,
            text="⚡ KI Trainings-Studio wird eingerichtet...",
            fg="#e5ecf6",
            bg="#0b0f17",
            font=("Segoe UI", 12, "bold"),
        )
        lbl_title.pack(pady=(22, 8))

        lbl_status = tk.Label(
            root,
            text="Prüfe Python-Umgebung (ohne Adminrechte)...",
            fg="#8b9bb4",
            bg="#0b0f17",
            font=("Segoe UI", 9),
            wraplength=440,
        )
        lbl_status.pack(pady=(0, 14))

        result: dict = {"venv_py": None, "error": None}

        def set_status(msg: str) -> None:
            root.after(0, lambda: lbl_status.config(text=msg))

        def worker() -> None:
            try:
                result["venv_py"] = ensure_bootstrap_venv(app_root, settings, set_status, install_ai=install_ai)
            except Exception as exc:
                result["error"] = str(exc)
            finally:
                root.after(0, root.destroy)

        threading.Thread(target=worker, daemon=True).start()
        root.mainloop()

        if result["error"]:
            err_root = tk.Tk()
            err_root.withdraw()
            messagebox.showerror("KI Trainings-Studio Setup-Fehler", result["error"])
            err_root.destroy()
            raise RuntimeError(result["error"])
        return result["venv_py"]
    except ImportError:
        return ensure_bootstrap_venv(app_root, settings, lambda m: print(m, flush=True), install_ai=install_ai)


def _get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def _load_tray_image(app_root: Path):
    from PIL import Image, ImageDraw

    meipass = Path(getattr(sys, "_MEIPASS", app_root))
    for p in (
        meipass / "icon_256.png",
        app_root / "frontend-ts" / "dist" / "icon_256.png",
        app_root / "frontend-ts" / "public" / "icon_256.png",
        meipass / "icon.ico",
        app_root / "frontend-ts" / "dist" / "icon.ico",
    ):
        if p.exists():
            try:
                return Image.open(p).convert("RGBA")
            except Exception:
                pass
    img = Image.new("RGBA", (64, 64), (11, 16, 32, 255))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((6, 6, 58, 58), radius=14, fill=(99, 102, 241, 255))
    return img


def run_control_window(active_url: str, active_port: int, app_root: Path) -> None:
    """Öffnet das Studio im normalen Standard-Browser, zeigt ein System-Tray-Symbol und ein minimierbares Steuerfenster."""
    if os.environ.get("KI_NO_AUTO_BROWSER") != "1":
        webbrowser.open(active_url)
    lan_url = f"http://{_get_lan_ip()}:{active_port}/status"

    try:
        import tkinter as tk

        root = tk.Tk()
        root.title("KI Trainings-Studio · Server läuft")
        root.geometry("460x225")
        root.resizable(False, False)
        root.configure(bg="#0b1020")

        meipass = Path(getattr(sys, "_MEIPASS", app_root))
        for ico in (
            meipass / "icon.ico",
            app_root / "frontend-ts" / "dist" / "icon.ico",
            app_root / "frontend-ts" / "public" / "icon.ico",
        ):
            if ico.exists():
                try:
                    root.iconbitmap(default=str(ico))
                    break
                except Exception:
                    pass

        tray_ref: dict = {"icon": None}

        def restore_window(_icon=None, _item=None):
            def _show():
                root.deiconify()
                root.lift()
                root.focus_force()
            root.after(0, _show)

        def quit_app(_icon=None, _item=None):
            def _exit():
                if tray_ref["icon"] is not None:
                    try:
                        tray_ref["icon"].stop()
                    except Exception:
                        pass
                    tray_ref["icon"] = None
                root.destroy()
            root.after(0, _exit)

        def ensure_tray_icon() -> bool:
            if tray_ref["icon"] is not None:
                return True
            try:
                import pystray
                from pystray import MenuItem as Item

                menu = pystray.Menu(
                    Item("🌐 Studio im Browser öffnen", lambda i, it: webbrowser.open(active_url), default=True),
                    Item("🪟 Steuerfenster anzeigen", restore_window),
                    Item("📱 LAN-Status öffnen", lambda i, it: webbrowser.open(lan_url)),
                    pystray.Menu.SEPARATOR,
                    Item("✕ Komplett beenden", quit_app),
                )
                ic = pystray.Icon(
                    "KI_Trainings_Studio",
                    _load_tray_image(app_root),
                    f"KI Trainings-Studio ({active_url})",
                    menu,
                )
                tray_ref["icon"] = ic
                threading.Thread(target=ic.run, daemon=True).start()
                return True
            except Exception:
                return False

        def minimize_to_tray():
            if ensure_tray_icon():
                root.withdraw()
            else:
                root.iconify()

        # System-Tray-Symbol sofort beim Start aktivieren
        tray_ok = ensure_tray_icon()

        hdr = tk.Frame(root, bg="#121a2f", highlightbackground="#1f2b47", highlightthickness=1, padx=14, pady=12)
        hdr.pack(fill="x", padx=14, pady=(14, 10))
        tk.Label(
            hdr,
            text="● KI Trainings-Studio läuft",
            bg="#121a2f",
            fg="#10b981",
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w")
        tk.Label(
            hdr,
            text=f"Studio UI: {active_url}\nLAN-Status (Handy): {lan_url}",
            bg="#121a2f",
            fg="#cbd5e1",
            justify="left",
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(4, 0))
        tk.Label(
            hdr,
            text=(
                "Symbol ist im Infobereich (Taskleiste rechts unten) aktiv. "
                "Schließen (×) minimiert in den Infobereich."
                if tray_ok
                else "Fenster minimiert in die Taskleiste; Server läuft im Hintergrund weiter."
            ),
            bg="#121a2f",
            fg="#8b9bb8",
            justify="left",
            wraplength=400,
            font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(6, 0))

        btns = tk.Frame(root, bg="#0b1020")
        btns.pack(fill="x", padx=14, pady=(4, 12))
        tk.Button(
            btns,
            text="🌐 Browser öffnen",
            command=lambda: webbrowser.open(active_url),
            bg="#6366f1",
            fg="#ffffff",
            activebackground="#4f46e5",
            relief="flat",
            padx=11,
            pady=7,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="left")
        tk.Button(
            btns,
            text="📥 Minimieren",
            command=minimize_to_tray,
            bg="#1e293b",
            fg="#e6edf8",
            relief="flat",
            padx=10,
            pady=7,
            font=("Segoe UI", 9),
            cursor="hand2",
        ).pack(side="left", padx=(8, 0))
        tk.Button(
            btns,
            text="⏹ Beenden",
            command=quit_app,
            bg="#7f1d1d",
            fg="#ffffff",
            activebackground="#991b1b",
            relief="flat",
            padx=12,
            pady=7,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="right")

        # Klick auf Fenster-X minimiert ins Tray (Server läuft sicher weiter)
        root.protocol("WM_DELETE_WINDOW", minimize_to_tray if tray_ok else quit_app)
        root.mainloop()
    except Exception:
        while True:
            time.sleep(1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="KI Trainings-Studio")
    parser.add_argument("--uninstall", action="store_true", help="Deinstalliert KI Trainings-Studio sauber")
    parser.add_argument("--silent", action="store_true", help="Stille Deinstallation ohne Rückfragen")
    parser.add_argument("--install-ai", action="store_true", help="Installiert lokale GPU-Trainingspakete automatisch")
    args, _unknown = parser.parse_known_args()

    app_root = get_app_root()
    if args.uninstall:
        run_uninstall(app_root, silent=args.silent)
        return

    register_windows_uninstall(app_root)
    settings = load_settings(app_root)
    install_ai = bool(args.install_ai or (app_root / ".pending_ai_setup").exists())
    venv_py = run_with_optional_splash(app_root, settings, install_ai=install_ai)

    env = dict(os.environ)
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    env.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    env.setdefault("USE_HUB_KERNELS", "NO")
    for env_key, cfg_key in (
        ("HF_HOME", "hf_home"),
        ("TORCH_HOME", "torch_home"),
        ("PIP_CACHE_DIR", "pip_cache_dir"),
        ("KI_TRAINING_ROOT", "training_root"),
        ("KI_OBSIDIAN_VAULT", "obsidian_vault"),
    ):
        if settings.get(cfg_key):
            env[env_key] = settings[cfg_key]

    rust_bin = find_rust_control_plane(app_root)
    if not rust_bin:
        raise RuntimeError(
            "Rust Control-Plane (ki-control-plane) nicht gefunden. "
            "Bitte mit 'cargo build --release' in backend-rust/ bauen oder das Setup neu ausführen."
        )

    active_port = pick_free_port(PORT, host=BIND_HOST)
    active_worker_port = pick_free_port(ML_WORKER_PORT, exclude={active_port}, host=HOST)
    active_url = f"http://{HOST}:{active_port}"

    env["KI_PROJECT_ROOT"] = str(app_root)
    env["KI_RUST_PORT"] = str(active_port)
    env["KI_RUST_BIND"] = f"{BIND_HOST}:{active_port}"
    env["KI_ML_WORKER_URL"] = f"http://{HOST}:{active_worker_port}"
    env["KI_PUBLIC_PORT"] = str(active_port)
    env["NO_PROXY"] = "127.0.0.1,localhost,::1"
    env["no_proxy"] = "127.0.0.1,localhost,::1"

    logs_dir = app_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    rust_log_path = logs_dir / "rust_control_plane.log"
    worker_log_path = logs_dir / "ml_worker.log"
    rust_log_fp = open(rust_log_path, "w", encoding="utf-8", errors="replace")
    worker_log_fp = open(worker_log_path, "w", encoding="utf-8", errors="replace")

    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    # 1. Start internal Python ML-Worker on localhost:<active_worker_port>
    ml_worker = subprocess.Popen(
        [str(venv_py), "-m", "uvicorn", "backend.main:app", "--host", HOST, "--port", str(active_worker_port)],
        cwd=str(app_root),
        env=env,
        stdout=worker_log_fp,
        stderr=worker_log_fp,
        creationflags=creationflags,
    )
    # 2. Start primary Rust Control-Plane on 0.0.0.0:<active_port>
    rust_server = subprocess.Popen(
        [str(rust_bin)],
        cwd=str(app_root),
        env=env,
        stdout=rust_log_fp,
        stderr=rust_log_fp,
        creationflags=creationflags,
    )

    try:
        if not wait_for_server(active_url, rust_server, rust_log_path, timeout_sec=35.0):
            raise RuntimeError(
                f"Rust Control-Plane konnte nicht rechtzeitig auf Port {active_port} gestartet werden.\n"
                f"Details siehe: {rust_log_path}"
            )

        run_control_window(active_url, active_port, app_root)
    finally:
        for proc in (rust_server, ml_worker):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        for fp in (rust_log_fp, worker_log_fp):
            try:
                fp.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
