param([Parameter(Mandatory=$true)][string]$Dataset)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$python = (Resolve-Path .venv/Scripts/python.exe).Path
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
function Invoke-ProjectModule {
    param([string]$Module, [string[]]$Arguments = @())
    & $python -m $Module @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Stage failed $Module" }
}
Invoke-ProjectModule src.data.audit @($Dataset)
Invoke-ProjectModule src.data.prepare @("train","validation")
Invoke-ProjectModule src.train
Invoke-ProjectModule src.evaluate @("--freeze")
Invoke-ProjectModule src.verify
Invoke-ProjectModule src.evaluate
Invoke-ProjectModule src.charts
Invoke-ProjectModule src.extended.prepare
Invoke-ProjectModule src.extended.train
Invoke-ProjectModule src.extended.evaluate
Invoke-ProjectModule src.extended.verify
Invoke-ProjectModule src.extended.chart
Invoke-ProjectModule pytest @("-q")
Invoke-ProjectModule src.showcase
Invoke-ProjectModule deployment.check_http
