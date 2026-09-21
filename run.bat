@echo off
title TRACE — IT Legal ^& Compliance Reasoning Engine
setlocal enabledelayedexpansion

:: Set project root
set "PROJECT_ROOT=%~dp0"
set "BACKEND_DIR=%PROJECT_ROOT%backend"
set "FRONTEND_DIR=%PROJECT_ROOT%frontend"

:MENU
cls
echo ================================================================
echo          TRACE — IT Legal ^& Compliance Reasoning Engine
echo ================================================================
echo.
echo   [1] Start Complete Platform (Backend + Frontend)
echo   [2] Start Backend API Only (FastAPI :8000)
echo   [3] Start Frontend Only (Next.js :3000)
echo   [4] Install / Update Dependencies (Python + npm)
echo   [5] Open TRACE in Browser
echo   [6] Exit
echo.
echo ================================================================
set /p CHOICE="Select an option (1-6) [Default: 1]: "

if "%CHOICE%"=="" set CHOICE=1
if "%CHOICE%"=="1" goto START_ALL
if "%CHOICE%"=="2" goto START_BACKEND
if "%CHOICE%"=="3" goto START_FRONTEND
if "%CHOICE%"=="4" goto INSTALL_DEPS
if "%CHOICE%"=="5" goto OPEN_BROWSER
if "%CHOICE%"=="6" goto EXIT_SCRIPT
goto MENU

:CHECK_PYTHON
if exist "%BACKEND_DIR%\.venv\Scripts\python.exe" (
    set "PY_CMD=%BACKEND_DIR%\.venv\Scripts\python.exe"
    set "UVICORN_CMD=%BACKEND_DIR%\.venv\Scripts\uvicorn.exe"
) else (
    where python >nul 2>nul
    if %errorlevel% neq 0 (
        echo [ERROR] Python not found. Please install Python 3.11+ and add it to PATH.
        pause
        goto MENU
    )
    set "PY_CMD=python"
    set "UVICORN_CMD=python -m uvicorn"
)
exit /b 0

:CHECK_NODE
where npm >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] npm / Node.js not found. Please install Node.js 18.17+ and add it to PATH.
    pause
    goto MENU
)
exit /b 0

:START_BACKEND
call :CHECK_PYTHON
echo.
echo Starting TRACE Backend API on http://localhost:8000 ...
start "TRACE Backend API (FastAPI :8000)" cmd /k "cd /d "%BACKEND_DIR%" && "%PY_CMD%" -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000"
if "%CHOICE%"=="2" (
    echo [OK] Backend window launched.
    echo API Docs available at: http://localhost:8000/docs
    pause
    goto MENU
)
exit /b 0

:START_FRONTEND
call :CHECK_NODE
if not exist "%FRONTEND_DIR%\node_modules" (
    echo.
    echo [WARN] node_modules not found in frontend directory.
    echo Installing npm dependencies first (this may take a minute)...
    pushd "%FRONTEND_DIR%"
    call npm install
    popd
)
echo.
echo Starting TRACE Frontend on http://localhost:3000 ...
start "TRACE Frontend (Next.js :3000)" cmd /k "cd /d "%FRONTEND_DIR%" && npm run dev"
if "%CHOICE%"=="3" (
    echo [OK] Frontend window launched.
    echo Dashboard available at: http://localhost:3000
    pause
    goto MENU
)
exit /b 0

:START_ALL
call :CHECK_PYTHON
call :CHECK_NODE

echo.
echo ================================================================
echo   Launching TRACE Services...
echo ================================================================
call :START_BACKEND
call :START_FRONTEND

echo.
echo ================================================================
echo   Services Started in Separate Windows!
echo.
echo   * Dashboard:        http://localhost:3000
echo   * Proof View Demo:  http://localhost:3000/findings/FIND-1024
echo   * TRACE Copilot:    http://localhost:3000/copilot
echo   * Backend API:      http://localhost:8000
echo   * OpenAPI Docs:     http://localhost:8000/docs
echo ================================================================
echo.
set /p OPEN_NOW="Open TRACE Dashboard in browser now? (Y/N) [Default: Y]: "
if /i "%OPEN_NOW%"=="" set OPEN_NOW=Y
if /i "%OPEN_NOW%"=="Y" (
    timeout /t 3 /nobreak >nul
    start http://localhost:3000
)
echo.
echo Press any key to return to the menu (services will keep running).
pause >nul
goto MENU

:INSTALL_DEPS
echo.
echo ================================================================
echo   Installing Dependencies...
echo ================================================================
call :CHECK_PYTHON
call :CHECK_NODE

echo.
echo [1/2] Setting up Backend Python Dependencies...
pushd "%BACKEND_DIR%"
if not exist ".venv" (
    echo Creating virtual environment in backend\.venv ...
    "%PY_CMD%" -m venv .venv
    set "PY_CMD=%BACKEND_DIR%\.venv\Scripts\python.exe"
)
"%PY_CMD%" -m pip install --upgrade pip
"%PY_CMD%" -m pip install -e .
popd

echo.
echo [2/2] Installing Frontend npm Dependencies...
pushd "%FRONTEND_DIR%"
call npm install
popd

echo.
echo [OK] All dependencies successfully installed!
pause
goto MENU

:OPEN_BROWSER
start http://localhost:3000
goto MENU

:EXIT_SCRIPT
echo Exiting TRACE Launcher.
exit /b 0
