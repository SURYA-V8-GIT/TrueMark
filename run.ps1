<#
.SYNOPSIS
    One-command PowerShell launcher for VisionAttend.
.DESCRIPTION
    Activates the local .venv environment and launches VisionAttend.
    Passes any optional arguments directly to main.py.
#>

$ErrorActionPreference = "Stop"
$ProjectRoot = $PSScriptRoot
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$ActivateScript = Join-Path $ProjectRoot ".venv\Scripts\Activate.ps1"

if (-not (Test-Path $VenvPython)) {
    Write-Error "Virtual environment not found at '.venv'. Create it with Python 3.12 and run: pip install -r requirements.txt"
    exit 1
}

if (Test-Path $ActivateScript) {
    try {
        . $ActivateScript
    } catch {
        # Continue using explicit .venv python if script execution policy blocks Activate.ps1
    }
}

Push-Location $ProjectRoot
try {
    & $VenvPython (Join-Path $ProjectRoot "main.py") @args
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
