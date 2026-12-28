# One command to run ScholarScout on Windows: .\start.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path .venv)) { python -m venv .venv }
# Install on the first run, after a failed install, and when the requirements change.
$done = ".venv\installed-requirements.txt"
if (-not (Test-Path $done) -or (Get-Content requirements.txt -Raw) -ne (Get-Content $done -Raw)) {
    .\.venv\Scripts\python -m pip install -q -r requirements.txt
    if ($LASTEXITCODE) { throw "Installing the requirements failed. Run this again once it is fixed." }
    Copy-Item requirements.txt $done
}
.\.venv\Scripts\python -m scholarscout @args
