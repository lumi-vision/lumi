@echo off
setlocal
cd /d "%~dp0"
if not defined UVICORN_PORT set "UVICORN_PORT=8765"
call :check_port
if errorlevel 11 goto blocked
if errorlevel 10 exit /b 0
if errorlevel 1 goto failed
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
call :check_port
if errorlevel 11 goto blocked
if errorlevel 10 exit /b 0
if errorlevel 1 goto failed
echo.
echo LUMI Player: http://127.0.0.1:%UVICORN_PORT%/
echo Press Ctrl+C to stop.
".venv\Scripts\python.exe" -m uvicorn server.main:app --host 127.0.0.1 --port "%UVICORN_PORT%" --workers 1
if errorlevel 1 goto failed
exit /b 0

:check_port
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" tools\check_local_port.py "%UVICORN_PORT%"
) else (
    python tools\check_local_port.py "%UVICORN_PORT%"
)
exit /b %ERRORLEVEL%

:blocked
pause
exit /b 1

:failed
echo.
echo Could not start LUMI. Check the error above.
pause
exit /b 1
