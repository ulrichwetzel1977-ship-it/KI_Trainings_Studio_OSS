r"""
KI Trainings-Studio — Standalone 1-Datei Windows Setup Installer (100% ohne Admin-Rechte).
Entpackt das komplette Studio nach %LOCALAPPDATA%\KI_Trainings_Studio (oder Wunschordner),
erstellt Desktop-/Startmenue-Verknuepfungen, registriert den Windows-Uninstaller (HKCU)
und richtet optional Python 3.12 + .venv direkt automatisch ein.
"""
import os
import shutil
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

APP_NAME = "KI Trainings-Studio"
APP_VERSION = "1.0.0"


def _resource_path(name: str) -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    p = base / name
    return p if p.exists() else (Path(__file__).resolve().parent / name)


def _create_shortcut(lnk_path: Path, target_exe: Path, icon_path: Path, work_dir: Path) -> None:
    lnk_path.parent.mkdir(parents=True, exist_ok=True)
    ps = (
        f'$ws = New-Object -ComObject WScript.Shell; '
        f'$s = $ws.CreateShortcut("{lnk_path}"); '
        f'$s.TargetPath = "{target_exe}"; '
        f'$s.WorkingDirectory = "{work_dir}"; '
        f'$s.IconLocation = "{icon_path}"; '
        f'$s.Description = "{APP_NAME}"; '
        f'$s.Save()'
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps],
        capture_output=True,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        timeout=20,
    )


def _register_uninstall(install_dir: Path, exe_path: Path) -> None:
    try:
        import winreg

        key_path = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\KI_Trainings_Studio"
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key_path) as key:
            winreg.SetValueEx(key, "DisplayName", 0, winreg.REG_SZ, APP_NAME)
            winreg.SetValueEx(key, "DisplayVersion", 0, winreg.REG_SZ, APP_VERSION)
            winreg.SetValueEx(key, "Publisher", 0, winreg.REG_SZ, "KI Trainings-Studio (Open Source)")
            winreg.SetValueEx(key, "DisplayIcon", 0, winreg.REG_SZ, str(exe_path))
            winreg.SetValueEx(key, "InstallLocation", 0, winreg.REG_SZ, str(install_dir))
            winreg.SetValueEx(key, "UninstallString", 0, winreg.REG_SZ, f'"{exe_path}" --uninstall')
            winreg.SetValueEx(key, "QuietUninstallString", 0, winreg.REG_SZ, f'"{exe_path}" --uninstall --silent')
            winreg.SetValueEx(key, "NoModify", 0, winreg.REG_DWORD, 1)
            winreg.SetValueEx(key, "NoRepair", 0, winreg.REG_DWORD, 1)
    except Exception:
        pass


def run_installer() -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    BG = "#0b1020"
    CARD = "#121a2f"
    INPUT = "#0d1426"
    FG = "#e6edf8"
    MUTED = "#8b9bb8"
    ACCENT = "#6366f1"
    GREEN = "#10b981"

    default_dir = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")) / "KI_Trainings_Studio"

    root = tk.Tk()
    root.title(f"{APP_NAME} v{APP_VERSION} — Setup (Ohne Admin-Rechte)")
    root.geometry("620x510")
    root.resizable(False, False)
    root.configure(bg=BG)

    icon_ico = _resource_path("icon.ico")
    if icon_ico.exists():
        try:
            root.iconbitmap(default=str(icon_ico))
        except Exception:
            pass

    # Header
    hdr = tk.Frame(root, bg=CARD, highlightbackground="#1f2b47", highlightthickness=1, padx=18, pady=14)
    hdr.pack(fill="x", padx=16, pady=(16, 10))
    tk.Label(hdr, text=f"🚀 {APP_NAME} Setup (v{APP_VERSION})", bg=CARD, fg=FG, font=("Segoe UI", 14, "bold")).pack(anchor="w")
    tk.Label(
        hdr,
        text="Installiert das komplette KI Trainings-Studio im Benutzerkonto – 100 % ohne Administratorrechte.",
        bg=CARD, fg=MUTED, font=("Segoe UI", 9),
    ).pack(anchor="w", pady=(3, 0))

    # Options Card
    body = tk.Frame(root, bg=CARD, highlightbackground="#1f2b47", highlightthickness=1, padx=18, pady=14)
    body.pack(fill="both", expand=True, padx=16, pady=(0, 10))

    tk.Label(body, text="Installationsordner:", bg=CARD, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w")
    dir_row = tk.Frame(body, bg=CARD)
    dir_row.pack(fill="x", pady=(4, 12))
    var_dir = tk.StringVar(value=str(default_dir))
    tk.Entry(dir_row, textvariable=var_dir, bg=INPUT, fg=FG, insertbackground=FG, relief="flat",
             highlightbackground="#283655", highlightthickness=1).pack(side="left", fill="x", expand=True, ipady=5, padx=(0, 8))

    def browse():
        c = filedialog.askdirectory(initialdir=var_dir.get() or str(Path.home()))
        if c:
            var_dir.set(c)

    tk.Button(dir_row, text="📁 Wählen", command=browse, bg="#1e293b", fg=FG, relief="flat", padx=10, pady=5, cursor="hand2").pack(side="left")

    var_desktop = tk.BooleanVar(value=True)
    var_startmenu = tk.BooleanVar(value=True)
    var_install_ai = tk.BooleanVar(value=True)
    var_launch = tk.BooleanVar(value=True)

    for text, var in (
        ("Desktop-Verknüpfung erstellen", var_desktop),
        ("Startmenü-Eintrag erstellen", var_startmenu),
        ("Lokale GPU-Trainingspakete (NVIDIA · AMD · Intel: PyTorch, Transformers, TRL) direkt mit einrichten", var_install_ai),
        ("KI Trainings-Studio nach der Installation direkt starten (richtet Python/.venv automatisch ein)", var_launch),
    ):
        tk.Checkbutton(
            body, text=text, variable=var, bg=CARD, fg=FG, selectcolor=INPUT,
            activebackground=CARD, activeforeground=FG, font=("Segoe UI", 9),
        ).pack(anchor="w", pady=3)

    status_lbl = tk.Label(body, text="Bereit zur Installation.", bg=CARD, fg=MUTED, font=("Segoe UI", 9))
    status_lbl.pack(anchor="w", pady=(14, 4))

    pb = ttk.Progressbar(body, mode="determinate", maximum=100)
    pb.pack(fill="x", pady=(0, 10))

    # Footer Buttons
    foot = tk.Frame(root, bg=BG)
    foot.pack(fill="x", padx=16, pady=(0, 16))

    btn_cancel = tk.Button(foot, text="Abbrechen", command=root.destroy, bg="#1e293b", fg=FG, relief="flat", padx=16, pady=8, cursor="hand2")
    btn_cancel.pack(side="right", padx=(8, 0))

    btn_install = tk.Button(foot, text="⬇️ Jetzt installieren", bg=ACCENT, fg="#ffffff", activebackground="#4f46e5",
                            relief="flat", padx=20, pady=8, font=("Segoe UI", 10, "bold"), cursor="hand2")
    btn_install.pack(side="right")

    def do_install():
        target = Path(var_dir.get().strip())
        if not str(target):
            messagebox.showerror("Fehler", "Bitte einen gültigen Installationsordner angeben.")
            return
        btn_install.configure(state="disabled")
        btn_cancel.configure(state="disabled")

        def _set(msg: str, pct: int):
            root.after(0, lambda: (status_lbl.configure(text=msg), pb.configure(value=pct)))

        def _worker():
            try:
                payload_zip = _resource_path("studio_payload.zip")
                if not payload_zip.exists():
                    raise FileNotFoundError("Installationspaket (studio_payload.zip) nicht gefunden.")

                _set("Erstelle Zielordner...", 10)
                target.mkdir(parents=True, exist_ok=True)

                _set("Entpacke KI Trainings-Studio Dateien...", 25)
                with zipfile.ZipFile(payload_zip, "r") as zf:
                    members = zf.infolist()
                    total = max(1, len(members))
                    for i, m in enumerate(members, 1):
                        zf.extract(m, target)
                        if i % 8 == 0 or i == total:
                            _set(f"Entpacke Dateien ({i}/{total})...", 25 + int((i / total) * 55))

                exe_path = target / "KI_Trainings_Studio.exe"
                ico_path = target / "frontend-ts" / "dist" / "icon.ico"
                if not ico_path.exists():
                    ico_path = exe_path

                _set("Erstelle Verknüpfungen & Windows-App-Eintrag (HKCU)...", 88)
                _register_uninstall(target, exe_path)

                if var_desktop.get():
                    _create_shortcut(Path.home() / "Desktop" / f"{APP_NAME}.lnk", exe_path, ico_path, target)
                if var_startmenu.get():
                    sm = Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
                    _create_shortcut(sm / f"{APP_NAME}.lnk", exe_path, ico_path, target)

                marker = target / ".pending_ai_setup"
                if var_install_ai.get():
                    marker.write_text("1", encoding="utf-8")
                elif marker.exists():
                    marker.unlink(missing_ok=True)

                _set("✅ Installation erfolgreich abgeschlossen!", 100)

                def _done():
                    status_lbl.configure(fg=GREEN)
                    extra_hint = (
                        "\n\nBeim ersten Start werden Python, .venv und alle lokalen GPU-Trainingspakete "
                        "(PyTorch, Transformers, TRL) vollautomatisch eingerichtet."
                        if var_install_ai.get()
                        else "\n\nController-Modus: Beim ersten Start wird nur die schlanke Web-UI eingerichtet "
                        "(ohne große PyTorch-Downloads)."
                    )
                    messagebox.showinfo(
                        "Installation abgeschlossen",
                        f"✅ {APP_NAME} v{APP_VERSION} wurde erfolgreich installiert nach:\n{target}{extra_hint}\n\n"
                        "Deinstallation jederzeit über Windows-Einstellungen → Apps möglich.",
                    )
                    if var_launch.get() and exe_path.exists():
                        cmd = [str(exe_path)]
                        if var_install_ai.get():
                            cmd.append("--install-ai")
                        subprocess.Popen(cmd, cwd=str(target))
                    root.destroy()

                root.after(0, _done)
            except Exception as e:
                err = str(e)
                def _err():
                    status_lbl.configure(text=f"Fehler: {err}", fg="#ef4444")
                    btn_install.configure(state="normal")
                    btn_cancel.configure(state="normal")
                    messagebox.showerror("Installationsfehler", err)
                root.after(0, _err)

        threading.Thread(target=_worker, daemon=True).start()

    btn_install.configure(command=do_install)
    root.mainloop()


if __name__ == "__main__":
    run_installer()
