param(
    [ValidateSet('decision','stack')] [string]$ProfileName='decision',
    [string]$ModelDirectory='./artifacts',
    [string]$Release='2026.12.20',
    [string]$Image='local/marketscreener:1.0',
    [int]$Port=8770,
    [switch]$Build
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$env:MS_IMAGE=$Image
$env:MS_RELEASE=$Release
$env:MS_MODEL_DIR=(Resolve-Path -LiteralPath $ModelDirectory).Path
$env:MS_PROFILE=$ProfileName
$env:MS_HOST_PORT=$Port.ToString()
$ErrorActionPreference='Continue'
docker compose config --quiet
if ($LASTEXITCODE) {throw 'Ошибочная конфигурация'}
if ($Build) {
    docker compose build inference
    if ($LASTEXITCODE) {throw 'Ошибка сборки'}
}
# Отдельный контейнер не затрагивает журнал работающей версии.
docker compose run --rm --no-deps inference python -m unittest test_ops.Deployment -q
if ($LASTEXITCODE) {throw 'Кандидат не прошёл проверку. Текущая версия сохранена.'}
docker compose up -d --no-build --wait --wait-timeout 90 inference
if ($LASTEXITCODE) {throw 'Проверка готовности не прошла. Верните предыдущую версию по инструкции.'}
$result=Invoke-RestMethod -Uri "http://127.0.0.1:$Port/ready" -TimeoutSec 10
if (!$result.ready -or $result.profile -ne $ProfileName -or $result.release -ne $Release) {throw 'Несовпадение версии'}
$result | ConvertTo-Json
