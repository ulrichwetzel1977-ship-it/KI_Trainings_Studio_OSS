# KI Trainings-Studio (Open Source) - Automatische Voraussetzungs-Pruefung & Einrichtung (100 % ohne Admin-Rechte)
# Prueft und installiert bei Bedarf automatisch: Python 3.12, .venv, Node.js (npm) und Rust (cargo).

function Refresh-UserPath {
    $extra = @(
        "$env:USERPROFILE\.cargo\bin",
        "$env:LOCALAPPDATA\Programs\Python\Python312",
        "$env:LOCALAPPDATA\Programs\Python\Python312\Scripts",
        "$env:LOCALAPPDATA\Programs\nodejs",
        "$env:ProgramFiles\nodejs"
    )
    foreach ($dir in $extra) {
        if ((Test-Path $dir) -and ($env:Path -notlike "*$dir*")) {
            $env:Path = "$dir;$env:Path"
        }
    }
}

function Find-Python312 {
    Refresh-UserPath
    $candidates = @(
        "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
        "$env:USERPROFILE\AppData\Local\Programs\Python\Python312\python.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { return [PSCustomObject]@{ Exe = $c; Args = @() } }
    }
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        & py -3.12 --version *> $null
        if ($LASTEXITCODE -eq 0) { return [PSCustomObject]@{ Exe = $pyLauncher.Source; Args = @("-3.12") } }
    }
    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($pyCmd) {
        & python -c "import sys; assert (3,10) <= sys.version_info[:2] <= (3,12)" *> $null
        if ($LASTEXITCODE -eq 0) { return [PSCustomObject]@{ Exe = $pyCmd.Source; Args = @() } }
    }
    return $null
}

function Ensure-Python312 {
    $py = Find-Python312
    if ($py) { return $py }

    Write-Host "[Setup] Python 3.10-3.12 nicht gefunden -> installiere Python 3.12 im Benutzerkonto (ohne Admin-Rechte)..." -ForegroundColor Yellow
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget) {
        & winget install --id Python.Python.3.12 -e --scope user --accept-source-agreements --accept-package-agreements --silent
        $py = Find-Python312
        if ($py) {
            Write-Host "[OK] Python 3.12 per winget installiert." -ForegroundColor Green
            return $py
        }
    }

    # Fallback: offizieller python.org User-Installer
    $tmpInstaller = Join-Path $env:TEMP "python-3.12.10-amd64.exe"
    $targetDir = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312"
    Write-Host "[Setup] Lade Python 3.12 Installer von python.org herunter..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe" -OutFile $tmpInstaller -UseBasicParsing
    Start-Process -FilePath $tmpInstaller -ArgumentList "/quiet","InstallAllUsers=0","TargetDir=$targetDir","PrependPath=1","Include_test=0","Include_launcher=0" -Wait
    Remove-Item $tmpInstaller -Force -ErrorAction SilentlyContinue

    $py = Find-Python312
    if ($py) {
        Write-Host "[OK] Python 3.12 im Benutzerkonto installiert." -ForegroundColor Green
        return $py
    }
    throw "Python 3.12 konnte nicht automatisch installiert werden. Bitte manuell von https://www.python.org/downloads/ installieren."
}

function Test-PyImports {
    param([string]$PythonExe, [string]$ImportStmt)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $PythonExe -c $ImportStmt 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } finally {
        $ErrorActionPreference = $prev
    }
}

function Ensure-Venv {
    param(
        [Parameter(Mandatory = $true)][string]$ProjectRoot,
        [switch]$InstallBuildTools
    )
    $localVenv = Join-Path $ProjectRoot ".venv"
    $venvPy = Join-Path $localVenv "Scripts\python.exe"
    $venvPip = Join-Path $localVenv "Scripts\pip.exe"

    if (-not (Test-Path $venvPy)) {
        $altVenv = Join-Path $env:LOCALAPPDATA "KI_Trainings_Studio\training\.venv\Scripts\python.exe"
        if (Test-Path $altVenv) {
            $venvPy = $altVenv
            $venvPip = Join-Path (Split-Path $altVenv -Parent) "pip.exe"
        }
    }

    if (-not (Test-Path $venvPy)) {
        $basePy = Ensure-Python312
        Write-Host "[Setup] Erstelle isolierte Python-Umgebung (.venv)..." -ForegroundColor Cyan
        if (Test-Path $localVenv) { Remove-Item $localVenv -Recurse -Force -ErrorAction SilentlyContinue }
        $venvArgs = @($basePy.Args) + @("-m", "venv", $localVenv)
        & $basePy.Exe @venvArgs
        if ($LASTEXITCODE -ne 0) { throw "Konnte Python .venv nicht erstellen." }
        $venvPy = Join-Path $localVenv "Scripts\python.exe"
        $venvPip = Join-Path $localVenv "Scripts\pip.exe"

        Write-Host "[Setup] Installiere Python Basis-Pakete (requirements-bootstrap.txt)..." -ForegroundColor Cyan
        & $venvPy -m pip install --quiet -U pip wheel
        $reqFile = Join-Path $ProjectRoot "requirements-bootstrap.txt"
        if (Test-Path $reqFile) {
            & $venvPip install --quiet -r $reqFile
        } else {
            & $venvPip install --quiet fastapi "uvicorn[standard]" pyyaml psutil python-multipart requests
        }
        if ($LASTEXITCODE -ne 0) { throw "Installation der Basis-Pakete fehlgeschlagen." }
    } else {
        if (-not (Test-PyImports $venvPy "import fastapi, uvicorn, yaml, psutil, requests, huggingface_hub, PIL")) {
            Write-Host "[Setup] Ergaenze fehlende Python Basis-Pakete..." -ForegroundColor Cyan
            $reqFile = Join-Path $ProjectRoot "requirements-bootstrap.txt"
            if (Test-Path $reqFile) {
                & $venvPy -m pip install --quiet -r $reqFile
            } else {
                & $venvPy -m pip install --quiet fastapi "uvicorn[standard]" pyyaml psutil python-multipart requests huggingface_hub pillow
            }
        }
    }

    if ($InstallBuildTools) {
        if (-not (Test-PyImports $venvPy "import PyInstaller, pystray, PIL")) {
            Write-Host "[Setup] Installiere Build-Pakete (pyinstaller, pystray, pillow)..." -ForegroundColor Cyan
            & $venvPy -m pip install --quiet pyinstaller pystray pillow
            if ($LASTEXITCODE -ne 0) { throw "Installation von pyinstaller/pystray/pillow fehlgeschlagen." }
        }
    }

    return $venvPy
}

function Ensure-NodeNpm {
    Refresh-UserPath
    if (Get-Command npm -ErrorAction SilentlyContinue) { return }

    Write-Host "[Setup] Node.js / npm nicht gefunden -> installiere Node.js LTS..." -ForegroundColor Yellow
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget) {
        & winget install --id OpenJS.NodeJS.LTS -e --scope user --accept-source-agreements --accept-package-agreements --silent
        Refresh-UserPath
        if (Get-Command npm -ErrorAction SilentlyContinue) {
            Write-Host "[OK] Node.js LTS installiert." -ForegroundColor Green
            return
        }
    }

    # Fallback: Portable Node.js ZIP direkt ins Benutzerprofil (%LOCALAPPDATA%\Programs\nodejs) - 0 Admin-Rechte!
    $nodeVer = "v22.14.0"
    $nodeZip = Join-Path $env:TEMP "node-$nodeVer-win-x64.zip"
    $nodeExtract = Join-Path $env:TEMP "node-$nodeVer-extract"
    $nodeTarget = Join-Path $env:LOCALAPPDATA "Programs\nodejs"
    Write-Host "[Setup] Lade portable Node.js $nodeVer (ohne Admin-Rechte) herunter..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri "https://nodejs.org/dist/$nodeVer/node-$nodeVer-win-x64.zip" -OutFile $nodeZip -UseBasicParsing
    if (Test-Path $nodeExtract) { Remove-Item $nodeExtract -Recurse -Force }
    Expand-Archive -Path $nodeZip -DestinationPath $nodeExtract -Force
    if (Test-Path $nodeTarget) { Remove-Item $nodeTarget -Recurse -Force }
    Move-Item (Join-Path $nodeExtract "node-$nodeVer-win-x64") $nodeTarget
    Remove-Item $nodeZip -Force -ErrorAction SilentlyContinue
    Remove-Item $nodeExtract -Recurse -Force -ErrorAction SilentlyContinue

    Refresh-UserPath
    if (Get-Command npm -ErrorAction SilentlyContinue) {
        Write-Host "[OK] Portable Node.js unter $nodeTarget eingerichtet." -ForegroundColor Green
        return
    }
    throw "Node.js / npm konnte nicht automatisch eingerichtet werden. Bitte manuell von https://nodejs.org/ installieren."
}

function Ensure-RustCargo {
    Refresh-UserPath
    if (Get-Command cargo -ErrorAction SilentlyContinue) { return }

    Write-Host "[Setup] Rust / Cargo nicht gefunden -> installiere Rust (rustup) im Benutzerkonto (ohne Admin-Rechte)..." -ForegroundColor Yellow
    $rustupExe = Join-Path $env:TEMP "rustup-init.exe"
    Invoke-WebRequest -Uri "https://win.rustup.rs/x86_64" -OutFile $rustupExe -UseBasicParsing
    Start-Process -FilePath $rustupExe -ArgumentList "-y","--profile","minimal","--default-toolchain","stable" -Wait -NoNewWindow
    Remove-Item $rustupExe -Force -ErrorAction SilentlyContinue

    Refresh-UserPath
    if (Get-Command cargo -ErrorAction SilentlyContinue) {
        Write-Host "[OK] Rust / Cargo erfolgreich installiert." -ForegroundColor Green
        return
    }
    throw "Rust / Cargo konnte nicht automatisch installiert werden. Bitte manuell von https://rustup.rs/ installieren."
}

function Ensure-FrontendBuilt {
    param(
        [Parameter(Mandatory = $true)][string]$ProjectRoot,
        [switch]$Force
    )
    $distIndex = Join-Path $ProjectRoot "frontend-ts\dist\index.html"
    if ((-not $Force) -and (Test-Path $distIndex)) { return }

    Ensure-NodeNpm
    $feDir = Join-Path $ProjectRoot "frontend-ts"
    Push-Location $feDir
    try {
        if (-not (Test-Path (Join-Path $feDir "node_modules"))) {
            Write-Host "[Build] Installiere Frontend-Pakete (npm install)..." -ForegroundColor Cyan
            if (Test-Path (Join-Path $feDir "package-lock.json")) {
                & npm ci
            } else {
                & npm install
            }
            if ($LASTEXITCODE -ne 0) { throw "npm install fehlgeschlagen." }
        }
        Write-Host "[Build] Baue TypeScript UI (frontend-ts/dist)..." -ForegroundColor Cyan
        & npm run build
        if ($LASTEXITCODE -ne 0) { throw "TypeScript UI Build fehlgeschlagen." }
    } finally {
        Pop-Location
    }
}

function Get-FreeTcpPort {
    param(
        [int]$Preferred = 8000,
        [int[]]$Exclude = @()
    )
    $candidates = @($Preferred, ($Preferred + 80), ($Preferred + 88), ($Preferred + 90), ($Preferred + 100))
    foreach ($p in $candidates) {
        if ($Exclude -contains $p) { continue }
        try {
            $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Any, $p)
            $listener.Start()
            $listener.Stop()
            return $p
        } catch {}
    }
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Any, 0)
    $listener.Start()
    $freePort = $listener.LocalEndpoint.Port
    $listener.Stop()
    return $freePort
}

function Ensure-RustBuilt {
    param(
        [Parameter(Mandatory = $true)][string]$ProjectRoot,
        [switch]$Force
    )
    $rootBin = Join-Path $ProjectRoot "ki-control-plane.exe"
    $relBin = Join-Path $ProjectRoot "backend-rust\target\release\ki-control-plane.exe"
    if ((-not $Force) -and (Test-Path $rootBin)) { return $rootBin }
    if ((-not $Force) -and (Test-Path $relBin)) { return $relBin }

    Ensure-RustCargo
    Write-Host "[Build] Baue Rust Control-Plane (ki-control-plane.exe)..." -ForegroundColor Cyan
    Push-Location (Join-Path $ProjectRoot "backend-rust")
    try {
        & cargo build --release
        if ($LASTEXITCODE -ne 0) { throw "Rust Build (cargo build --release) fehlgeschlagen." }
    } finally {
        Pop-Location
    }
    return $relBin
}
