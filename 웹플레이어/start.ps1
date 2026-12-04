$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$port = if ($env:UVICORN_PORT) { $env:UVICORN_PORT } else { '8765' }

function Test-LaunchPort {
    $python = if (Test-Path -LiteralPath '.venv\Scripts\python.exe') { '.venv\Scripts\python.exe' } else { 'python' }
    & $python 'tools\check_local_port.py' $port
}

Test-LaunchPort
if ($LASTEXITCODE -eq 10) { exit 0 }
if ($LASTEXITCODE -ne 0) { exit 1 }
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 이상이 필요합니다.' }
}
& '.venv\Scripts\python.exe' -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw '패키지를 설치하지 못했습니다.' }
Test-LaunchPort
if ($LASTEXITCODE -eq 10) { exit 0 }
if ($LASTEXITCODE -ne 0) { exit 1 }
Write-Host "LUMI Player: http://127.0.0.1:${port}/"
& '.venv\Scripts\python.exe' -m uvicorn server.main:app --host 127.0.0.1 --port $port --workers 1
exit $LASTEXITCODE
