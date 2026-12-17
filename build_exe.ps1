# Kompiliert launcher.py in eine eigenstaendige Windows-App (dist\KI_Trainings_Studio.exe)
# Prueft & installiert fehlende Python/PyInstaller-Pakete automatisch – ohne Admin-Rechte!
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

. (Join-Path $PSScriptRoot "scripts\ensure_prereqs.ps1")
$VenvPython = Ensure-Venv -ProjectRoot $PSScriptRoot -InstallBuildTools

Write-Host "Baue KI_Trainings_Studio.exe (ohne Konsolenfenster, inkl. System-Tray)..." -ForegroundColor Cyan
& $VenvPython -m PyInstaller `
    --onefile `
    --noconsole `
    --icon "frontend-ts\public\icon.ico" `
    --add-data "frontend-ts\public\icon.ico;." `
    --add-data "frontend-ts\public\icon_256.png;." `
    --hidden-import pystray `
    --hidden-import PIL `
    --name "KI_Trainings_Studio" `
    launcher.py

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host ""
Write-Host "Fertig! Die ausfuehrbare Datei liegt unter: .\dist\KI_Trainings_Studio.exe" -ForegroundColor Green
Write-Host "Fuer andere Rechner: Nutze den Setup-Installer (.\build_installer.ps1) inkl. Rust Control-Plane & TypeScript UI." -ForegroundColor Yellow
