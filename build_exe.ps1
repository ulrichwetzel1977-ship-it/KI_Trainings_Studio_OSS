# Kompiliert launcher.py in eine eigenstaendige, schlanke Windows-App (dist\KI_Trainings_Studio.exe)
# Keine Administratorrechte erforderlich!
$ErrorActionPreference = "Stop"

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$VenvPip = Join-Path $PSScriptRoot ".venv\Scripts\pip.exe"
if (-not (Test-Path $VenvPython)) {
    $VenvPython = "python"
    $VenvPip = "pip"
}

Write-Host "Pruefe PyInstaller..." -ForegroundColor Cyan
& $VenvPip install --quiet pyinstaller

Write-Host "Baue KI_Trainings_Studio.exe (ohne Konsolenfenster)..." -ForegroundColor Cyan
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

Write-Host ""
Write-Host "Fertig! Die ausfuehrbare Datei liegt unter: .\dist\KI_Trainings_Studio.exe" -ForegroundColor Green
Write-Host "Fuer andere Rechner: Nutze den Setup-Installer (build_installer.ps1) inkl. Rust Control-Plane & TypeScript UI." -ForegroundColor Yellow
