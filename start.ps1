# Startet das KI Trainings-Studio (Rust Control-Plane + TypeScript UI + interner Python ML-Worker)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$BaseData = Join-Path $env:LOCALAPPDATA "KI_Trainings_Studio"
$env:HF_HOME = if ($env:HF_HOME) { $env:HF_HOME } else { Join-Path $BaseData "ai_cache\huggingface" }
$env:TORCH_HOME = if ($env:TORCH_HOME) { $env:TORCH_HOME } else { Join-Path $BaseData "ai_cache\torch" }
$env:HF_HUB_DISABLE_XET = "1"
$env:HF_HUB_DOWNLOAD_TIMEOUT = "60"
$env:USE_HUB_KERNELS = "NO"
$env:KI_PROJECT_ROOT = $PSScriptRoot
$env:KI_RUST_PORT = if ($env:KI_RUST_PORT) { $env:KI_RUST_PORT } else { "8000" }
$env:KI_RUST_BIND = "0.0.0.0:$($env:KI_RUST_PORT)"
$env:KI_ML_WORKER_URL = "http://127.0.0.1:8001"
$env:KI_PUBLIC_PORT = $env:KI_RUST_PORT

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    $AltVenv = Join-Path $BaseData "training\.venv\Scripts\python.exe"
    if (Test-Path $AltVenv) { $VenvPython = $AltVenv }
}
if (-not (Test-Path $VenvPython)) {
    Write-Error "Python-Umgebung (.venv) nicht gefunden."
    exit 1
}

$RustBin = Join-Path $PSScriptRoot "ki-control-plane.exe"
if (-not (Test-Path $RustBin)) {
    $RustBin = Join-Path $PSScriptRoot "backend-rust\target\release\ki-control-plane.exe"
}
if (-not (Test-Path $RustBin)) {
    Write-Host "Baue Rust Control-Plane (ki-control-plane.exe)..." -ForegroundColor Cyan
    $env:Path = "$env:USERPROFILE\.cargo\bin;" + $env:Path
    Push-Location (Join-Path $PSScriptRoot "backend-rust")
    cargo build --release
    Pop-Location
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$LanIP = try {
    (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" -and $_.PrefixOrigin -ne "WellKnown" } |
        Select-Object -First 1 -ExpandProperty IPAddress)
} catch { $null }

Write-Host "Starte internen Python ML-Worker auf http://127.0.0.1:8001 ..." -ForegroundColor DarkCyan
$WorkerProc = Start-Process -FilePath $VenvPython -ArgumentList "-m","uvicorn","backend.main:app","--host","127.0.0.1","--port","8001" -WorkingDirectory $PSScriptRoot -PassThru -NoNewWindow

try {
    Write-Host "Starte KI Trainings-Studio (Rust + TypeScript) auf http://127.0.0.1:$($env:KI_RUST_PORT) ..." -ForegroundColor Cyan
    if ($LanIP) {
        Write-Host "Handy / LAN-Statusseite (Nur-Lese): http://${LanIP}:$($env:KI_RUST_PORT)/status" -ForegroundColor Green
    }
    & $RustBin
} finally {
    if ($WorkerProc -and -not $WorkerProc.HasExited) {
        Stop-Process -Id $WorkerProc.Id -Force -ErrorAction SilentlyContinue
    }
}
