$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$VenvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) { $VenvPy = "python" }

# 1. Build TypeScript UI (frontend-ts/dist)
Write-Host "Baue TypeScript UI (frontend-ts/dist)..." -ForegroundColor Cyan
Push-Location (Join-Path $PSScriptRoot "frontend-ts")
npm run build
Pop-Location
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 2. Build Rust Control-Plane (ki-control-plane.exe)
Write-Host "Baue Rust Control-Plane (ki-control-plane.exe)..." -ForegroundColor Cyan
$env:Path = "$env:USERPROFILE\.cargo\bin;" + $env:Path
Push-Location (Join-Path $PSScriptRoot "backend-rust")
cargo build --release
Pop-Location
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 3. Build Launcher EXE (KI_Trainings_Studio.exe)
& ".\build_exe.ps1"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 4. Pack studio_payload.zip (Rust binary + TypeScript UI + Python ML-Worker + locales, no legacy frontend)
$StageDir = Join-Path $PSScriptRoot "build\installer_stage"
if (Test-Path $StageDir) { Remove-Item $StageDir -Recurse -Force }
New-Item -ItemType Directory -Path $StageDir -Force | Out-Null

Copy-Item ".\dist\KI_Trainings_Studio.exe" "$StageDir\KI_Trainings_Studio.exe" -Force
Copy-Item ".\backend-rust\target\release\ki-control-plane.exe" "$StageDir\ki-control-plane.exe" -Force
Copy-Item ".\backend" "$StageDir\backend" -Recurse -Force
if (Test-Path ".\locales") { Copy-Item ".\locales" "$StageDir\locales" -Recurse -Force }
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

# 5. Build single-file Setup EXE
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
