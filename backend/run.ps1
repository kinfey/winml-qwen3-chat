# Starts the WinML Qwen3 chat backend on http://127.0.0.1:8000
# Usage:  .\run.ps1
$ErrorActionPreference = "Stop"

# Activate the winml-cli virtual environment (created per the repo README).
$venv = Join-Path $HOME "winml-env\Scripts\Activate.ps1"
if (Test-Path $venv) {
    . $venv
} else {
    Write-Warning "winml-env not found at $venv. Activate your winml-cli environment manually."
}

# Ensure FastAPI/uvicorn are present (idempotent).
python -m pip install --quiet --disable-pip-version-check fastapi uvicorn | Out-Null

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here
python server.py
