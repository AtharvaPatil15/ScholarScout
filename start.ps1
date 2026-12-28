# One command to run ScholarScout on Windows: .\start.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path .venv)) {
    python -m venv .venv
    .\.venv\Scripts\python -m pip install -q -r requirements.txt
}
.\.venv\Scripts\python -m scholarscout @args
