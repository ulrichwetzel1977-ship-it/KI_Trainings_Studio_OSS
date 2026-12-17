# Startet das KI Trainings-Studio (Rust Control-Plane + TypeScript UI + interner Python ML-Worker)
# Prueft und installiert fehlende Voraussetzungen (Python, .venv, Node/npm, Rust/Cargo) vollautomatisch ohne Admin-Rechte.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

. (Join-Path $PSScriptRoot "scripts\ensure_prereqs.ps1")

$BaseData = Join-Path $env:LOCALAPPDATA "KI_Trainings_Studio"
$env:HF_HOME = if ($env:HF_HOME) { $env:HF_HOME } else { Join-Path $BaseData "ai_cache\huggingface" }
$env:TORCH_HOME = if ($env:TORCH_HOME) { $env:TORCH_HOME } else { Join-Path $BaseData "ai_cache\torch" }
$env:HF_HUB_DISABLE_XET = "1"
$env:HF_HUB_DOWNLOAD_TIMEOUT = "60"
$env:USE_HUB_KERNELS = "NO"
$env:NO_PROXY = "127.0.0.1,localhost,::1"
$env:no_proxy = "127.0.0.1,localhost,::1"
$env:KI_PROJECT_ROOT = $PSScriptRoot
$env:KI_RUST_PORT = if ($env:KI_RUST_PORT) { $env:KI_RUST_PORT } else { "8000" }
$env:KI_RUST_BIND = "0.0.0.0:$($env:KI_RUST_PORT)"
$env:KI_ML_WORKER_URL = "http://127.0.0.1:8001"
$env:KI_PUBLIC_PORT = $env:KI_RUST_PORT

# 1. Voraussetzungen automatisch pruefen & fehlende Tools/Builds nachladen
$VenvPython = Ensure-Venv -ProjectRoot $PSScriptRoot
Ensure-FrontendBuilt -ProjectRoot $PSScriptRoot
$RustBin = Ensure-RustBuilt -ProjectRoot $PSScriptRoot

$LanIP = try {
    (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" -and $_.PrefixOrigin -ne "WellKnown" } |
        Select-Object -First 1 -ExpandProperty IPAddress)
} catch { $null }

Write-Host "Starte internen Python ML-Worker auf http://127.0.0.1:8001 ..." -ForegroundColor DarkCyan
$WorkerProc = Start-Process -FilePath $VenvPython -ArgumentList "-m","uvicorn","backend.main:app","--host","127.0.0.1","--port","8001" -WorkingDirectory $PSScriptRoot -PassThru -NoNewWindow

try {
    $StudioUrl = "http://127.0.0.1:$($env:KI_RUST_PORT)"
    Write-Host "Starte KI Trainings-Studio (Rust + TypeScript) auf $StudioUrl ..." -ForegroundColor Cyan
    if ($LanIP) {
        Write-Host "Handy / LAN-Statusseite (Nur-Lese): http://${LanIP}:$($env:KI_RUST_PORT)/status" -ForegroundColor Green
    }
    Start-Job -ScriptBlock {
        param($u)
        Start-Sleep -Seconds 2
        Start-Process $u
    } -ArgumentList $StudioUrl | Out-Null
    & $RustBin
} finally {
    if ($WorkerProc -and -not $WorkerProc.HasExited) {
        Stop-Process -Id $WorkerProc.Id -Force -ErrorAction SilentlyContinue
    }
}
