$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$python=(Resolve-Path .venv/Scripts/python.exe).Path
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MS_DIRECTION_FEATURE_SET='all'
$env:MS_TRANSPORT='local'
foreach ($module in @('src.demo','src.showcase','deployment.check_http')) {
    & $python -m $module
    if ($LASTEXITCODE -ne 0) {throw "Demo failed $module"}
}
