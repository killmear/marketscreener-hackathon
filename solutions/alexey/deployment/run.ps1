$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
& .\.venv\Scripts\python.exe -m uvicorn src.service.unified:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
