"""
100% non-admin Windows App registration (HKCU Uninstall) & residue-free self-uninstaller
for KI Trainings-Studio.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List

APP_NAME = "KI Trainings-Studio"
UNINSTALL_REG_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\KI_Trainings_Studio"


def _read_version(app_root: Path) -> str:
    pyproj = app_root / "pyproject.toml"
    if pyproj.exists():
        try:
            for line in pyproj.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("version"):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
        except Exception:
            pass
    return "1.0.0"


def register_windows_uninstall(app_root: Path) -> None:
    """Register KI Trainings-Studio under HKCU (no admin required) so it appears in Windows Settings -> Apps."""
    if platform.system() != "Windows" or not getattr(sys, "frozen", False):
        return
    try:
        import winreg

        exe_path = Path(sys.executable).resolve()
        version = _read_version(app_root)
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, UNINSTALL_REG_KEY) as key:
            winreg.SetValueEx(key, "DisplayName", 0, winreg.REG_SZ, APP_NAME)
            winreg.SetValueEx(key, "DisplayVersion", 0, winreg.REG_SZ, version)
            winreg.SetValueEx(key, "Publisher", 0, winreg.REG_SZ, "KI Trainings-Studio (Open Source)")
            winreg.SetValueEx(key, "DisplayIcon", 0, winreg.REG_SZ, str(exe_path))
            winreg.SetValueEx(key, "InstallLocation", 0, winreg.REG_SZ, str(exe_path.parent))
            winreg.SetValueEx(key, "UninstallString", 0, winreg.REG_SZ, f'"{exe_path}" --uninstall')
            winreg.SetValueEx(key, "QuietUninstallString", 0, winreg.REG_SZ, f'"{exe_path}" --uninstall --silent')
            winreg.SetValueEx(key, "NoModify", 0, winreg.REG_DWORD, 1)
            winreg.SetValueEx(key, "NoRepair", 0, winreg.REG_DWORD, 1)
    except Exception:
        pass


def unregister_windows_uninstall() -> None:
    if platform.system() != "Windows":
        return
    try:
        import winreg

        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, UNINSTALL_REG_KEY)
    except Exception:
        pass


def _stop_running_studio_processes() -> None:
    try:
        import psutil

        my_pid = os.getpid()
        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                if proc.info["pid"] == my_pid:
                    continue
                cmd = " ".join(proc.info.get("cmdline") or []).lower()
                if "backend.main:app" in cmd or "ki_trainings_studio" in (proc.info.get("name") or "").lower():
                    proc.terminate()
            except Exception:
                continue
    except Exception:
        pass


def _remove_shortcuts() -> None:
    if platform.system() != "Windows":
        return
    candidates: List[Path] = [
        Path.home() / "Desktop" / "KI Trainings-Studio.lnk",
        Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "KI Trainings-Studio.lnk",
    ]
    for lnk in candidates:
        try:
            if lnk.exists():
                lnk.unlink(missing_ok=True)
        except Exception:
            pass


def _schedule_self_delete(exe_path: Path) -> None:
    if platform.system() != "Windows" or not exe_path.exists():
        return
    cmd = f'timeout /t 2 /nobreak >nul & del /f /q "{exe_path}"'
    subprocess.Popen(
        ["cmd.exe", "/c", cmd],
        creationflags=subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS,
        close_fds=True,
    )


def run_uninstall(app_root: Path, silent: bool = False) -> None:
    """Cleanly remove KI Trainings-Studio settings, local .venv, registry entries & executable."""
    settings: dict = {}
    sf = app_root / "settings.json"
    if sf.exists():
        try:
            settings = json.loads(sf.read_text(encoding="utf-8"))
        except Exception:
            settings = {}

    local_venv = app_root / ".venv"
    training_root = Path(settings.get("training_root") or "")
    delete_user_data = False

    if not silent:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        ok = messagebox.askyesno(
            f"{APP_NAME} deinstallieren",
            f"Möchtest du {APP_NAME} sauber deinstallieren?\n\n"
            f"Entfernt werden:\n"
            f"• Lokale Programm-Umgebung (.venv) & settings.json\n"
            f"• Windows-App-Eintrag (HKCU), Verknüpfungen & Programmdatei",
        )
        if not ok:
            root.destroy()
            return

        if training_root and training_root.exists():
            delete_user_data = messagebox.askyesno(
                "Trainingsdaten & Adapter löschen?",
                f"Sollen auch deine Trainingsdaten, Adapter & Exporte unter:\n{training_root}\n"
                "gelöscht werden?\n\n(Nein = deine Modelle & Datensätze bleiben sicher erhalten)",
            )
        root.destroy()

    _stop_running_studio_processes()

    if local_venv.exists():
        shutil.rmtree(local_venv, ignore_errors=True)
    if sf.exists():
        try:
            sf.unlink(missing_ok=True)
        except Exception:
            pass

    if delete_user_data and training_root and training_root.exists():
        shutil.rmtree(training_root, ignore_errors=True)

    unregister_windows_uninstall()
    _remove_shortcuts()

    if getattr(sys, "frozen", False):
        _schedule_self_delete(Path(sys.executable).resolve())

    if not silent:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        messagebox.showinfo(
            f"{APP_NAME} deinstalliert",
            f"✅ {APP_NAME} wurde sauber deinstalliert.",
        )
        root.destroy()
