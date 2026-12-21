# Baut den kompletten Windows 1-Datei-Setup-Installer (dist\KI_Trainings_Studio_Setup-1.0.0.exe)
# Prueft & installiert fehlende Tools (Python, .venv, Node/npm, Rust/Cargo, PyInstaller) automatisch ohne Admin-Rechte.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

. (Join-Path $PSScriptRoot "scripts\ensure_prereqs.ps1")

# 1. Voraussetzungen pruefen & automatisch einrichten
$VenvPy = Ensure-Venv -ProjectRoot $PSScriptRoot -InstallBuildTools

# 2. TypeScript UI frisch bauen (frontend-ts/dist)
Ensure-FrontendBuilt -ProjectRoot $PSScriptRoot -Force

# 3. Rust Control-Plane frisch bauen (ki-control-plane.exe)
$RustBin = Ensure-RustBuilt -ProjectRoot $PSScriptRoot -Force

# 4. Launcher EXE bauen (KI_Trainings_Studio.exe)
& ".\build_exe.ps1"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 5. studio_payload.zip packen
$StageDir = Join-Path $PSScriptRoot "build\installer_stage"
if (Test-Path $StageDir) { Remove-Item $StageDir -Recurse -Force }
New-Item -ItemType Directory -Path $StageDir -Force | Out-Null

Copy-Item ".\dist\KI_Trainings_Studio.exe" "$StageDir\KI_Trainings_Studio.exe" -Force
Copy-Item $RustBin "$StageDir\ki-control-plane.exe" -Force
Copy-Item ".\backend" "$StageDir\backend" -Recurse -Force
if (Test-Path ".\scripts") { Copy-Item ".\scripts" "$StageDir\scripts" -Recurse -Force }
if (Test-Path ".\locales") { Copy-Item ".\locales" "$StageDir\locales" -Recurse -Force }
if (Test-Path ".\ki") { Copy-Item ".\ki" "$StageDir\ki" -Recurse -Force }
if (Test-Path ".\libs\ki-chat-kit") {
    New-Item -ItemType Directory -Path "$StageDir\libs\ki-chat-kit" -Force | Out-Null
    foreach ($sub in @("python", "spec", "ui", "environments", "prompts")) {
        if (Test-Path ".\libs\ki-chat-kit\$sub") {
            Copy-Item ".\libs\ki-chat-kit\$sub" "$StageDir\libs\ki-chat-kit\$sub" -Recurse -Force
        }
    }
}
New-Item -ItemType Directory -Path "$StageDir\frontend-ts" -Force | Out-Null
Copy-Item ".\frontend-ts\dist" "$StageDir\frontend-ts\dist" -Recurse -Force
foreach ($f in @("pyproject.toml", "requirements-bootstrap.txt", "start.ps1", "start_linux.sh", "start_macos.command", "README.md", "LICENSE")) {
    if (Test-Path $f) { Copy-Item $f "$StageDir\$f" -Force }
}
Get-ChildItem $StageDir -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

$PayloadZip = Join-Path $PSScriptRoot "build\studio_payload.zip"
if (Test-Path $PayloadZip) { Remove-Item $PayloadZip -Force }
Write-Host "Packe studio_payload.zip ..." -ForegroundColor Cyan
Compress-Archive -Path "$StageDir\*" -DestinationPath $PayloadZip -CompressionLevel Optimal

# 6. Single-File Setup EXE bauen
Write-Host "Baue KI_Trainings_Studio_Setup-1.0.0.exe ..." -ForegroundColor Cyan
& $VenvPy -m PyInstaller `
    --noconfirm `
    --clean `
    --onefile `
    --windowed `
    --name "KI_Trainings_Studio_Setup-1.0.0" `
    --icon "frontend-ts\public\icon.ico" `
    --add-data "$PayloadZip;." `
    --add-data "frontend-ts\public\icon.ico;." `
    installer_gui.py

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Fertig! Setup-Installer: .\dist\KI_Trainings_Studio_Setup-1.0.0.exe" -ForegroundColor Green
