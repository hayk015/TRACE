@echo off
setlocal enabledelayedexpansion
title TRACE - Traceable Reasoning ^& Compliance Engine

cd /d "%~dp0"

:: Clear any conflicting PYTHONPATH from other Python installations
set PYTHONPATH=

:: Support direct command-line arguments: run.bat [start|backend|frontend|install|test|menu]
if /i "%~1"=="start" goto start_all
if /i "%~1"=="all" goto start_all
if /i "%~1"=="backend" goto start_backend
if /i "%~1"=="frontend" goto start_frontend
if /i "%~1"=="install" goto install_deps
if /i "%~1"=="test" goto run_tests
if /i "%~1"=="menu" goto menu

:menu
echo ======================================================================
echo    TRACE - Traceable Reasoning ^& Compliance Engine
echo ======================================================================
echo.
echo Select an option:
echo   [1] Start Full Application (Backend + Frontend)  [DEFAULT]
echo   [2] Start Backend Only     (FastAPI on http://127.0.0.1:8000)
echo   [3] Start Frontend Only    (Next.js on http://localhost:3000)
echo   [4] Install / Update Dependencies
echo   [5] Run Tests              (pytest + next build)
echo   [6] Exit
echo.
set CHOICE=1
set /p CHOICE="Enter choice [1-6, default=1]: "

if "%CHOICE%"=="1" goto start_all
if "%CHOICE%"=="2" goto start_backend
if "%CHOICE%"=="3" goto start_frontend
if "%CHOICE%"=="4" goto install_deps
if "%CHOICE%"=="5" goto run_tests
if "%CHOICE%"=="6" goto end
if "%CHOICE%"=="" goto start_all
echo Invalid choice. Starting full application by default...
echo.
goto start_all

:install_deps
echo.
echo ======================================================================
echo   Installing Dependencies...
echo ======================================================================
echo.

echo [1/4] Setting up Python virtual environment...
if not exist "backend\.venv\Scripts\python.exe" (
    echo Creating backend\.venv...
    python -m venv backend\.venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        echo Ensure Python 3.11+ is installed and available on PATH.
        pause
        goto menu
    )
)

echo [2/4] Installing backend dependencies...
cd /d "%~dp0backend"
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -e ".[dev]"
if errorlevel 1 (
    if exist "requirements.txt" pip install -r requirements.txt
)
cd /d "%~dp0"

echo [3/4] Checking environment configurations...
if not exist "backend\.env" (
    echo Creating backend\.env from .env.example...
    copy "backend\.env.example" "backend\.env" >nul
)
if not exist "frontend\.env.local" (
    echo Creating frontend\.env.local from .env.example...
    copy "frontend\.env.example" "frontend\.env.local" >nul
)

echo [4/4] Installing frontend npm packages...
cd /d "%~dp0frontend"
call npm install
cd /d "%~dp0"

echo.
echo [OK] All dependencies installed successfully!
echo.
if "%~1"=="" pause
goto menu

:start_backend
echo.
echo ======================================================================
echo   Starting Backend API Server...
echo ======================================================================
echo.
if not exist "backend\.env" (
    copy "backend\.env.example" "backend\.env" >nul
)

cd /d "%~dp0"
set HF_HOME=D:\huggingface
echo Starting TRACE Backend API on http://127.0.0.1:8000 ...
echo Swagger UI at http://127.0.0.1:8000/docs
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --app-dir backend --reload
cd /d "%~dp0"
goto menu

:start_frontend
echo.
echo ======================================================================
echo   Starting Frontend Next.js Server...
echo ======================================================================
echo.
if not exist "frontend\node_modules" (
    echo Frontend node_modules not found.
    echo Running npm install first...
    cd /d "%~dp0frontend"
    call npm install
    cd /d "%~dp0"
)
if not exist "frontend\.env.local" (
    copy "frontend\.env.example" "frontend\.env.local" >nul
)

cd /d "%~dp0frontend"
echo Starting TRACE Frontend on http://localhost:3000 ...
call npm run dev
cd /d "%~dp0"
goto menu

:start_all
echo.
echo ======================================================================
echo   Starting TRACE Full Platform (Model + Backend + Frontend)...
echo ======================================================================
echo.

:: Auto-check prerequisites
if not exist "frontend\node_modules" (
    echo Frontend dependencies not found. Installing...
    cd /d "%~dp0frontend"
    call npm install
    cd /d "%~dp0"
)

if not exist "backend\.env" (
    copy "backend\.env.example" "backend\.env" >nul
)
if not exist "frontend\.env.local" (
    copy "frontend\.env.example" "frontend\.env.local" >nul
)

echo [1/3] Launching Fine-Tuned Model Server (trace-llama3.1-v3 on :8001)...
start "TRACE - Model Server (:8001)" /D "%~dp0" cmd /k "title TRACE Model Server (:8001) && set HF_HOME=D:\huggingface && echo =================================================== && echo   TRACE Model Server running on http://127.0.0.1:8001 && echo   Model: trace-llama3.1-v3 (RTX A2000 GPU) && echo =================================================== && echo. && python finetune/serve_v3.py"

echo [2/3] Launching Backend API in a separate window (:8000)...
start "TRACE - Backend API (:8000)" /D "%~dp0" cmd /k "title TRACE Backend API (:8000) && set HF_HOME=D:\huggingface && echo =================================================== && echo   TRACE Backend API running on http://127.0.0.1:8000 && echo   Swagger Docs: http://127.0.0.1:8000/docs && echo =================================================== && echo. && python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --app-dir backend --reload"

echo [3/3] Launching Frontend Server in a separate window (:3000)...
start "TRACE - Frontend (:3000)" /D "%~dp0frontend" cmd /k "title TRACE Frontend (:3000) && echo =================================================== && echo   TRACE Frontend starting on http://localhost:3000 && echo =================================================== && echo. && npm run dev"

echo.
echo ======================================================================
echo   All 3 Services Launched!
echo ======================================================================
echo   Model Server:  http://127.0.0.1:8001 (trace-llama3.1-v3)
echo   Backend API:   http://127.0.0.1:8000
echo   Frontend App:  http://localhost:3000
echo   API Docs:      http://127.0.0.1:8000/docs
echo   Health Check:  http://127.0.0.1:8000/health
echo ======================================================================
echo.
echo Waiting for Model Server to load weights into GPU VRAM (~15 seconds)...
:wait_model
curl.exe --connect-timeout 1 -s http://127.0.0.1:8001/health 2>nul | findstr /i "ok" >nul
if errorlevel 1 (
    <nul set /p=.
    ping 127.0.0.1 -n 3 >nul
    goto wait_model
)
echo.
echo [OK] TRACE v3 Model is live and ready on GPU!
echo Opening browser to http://localhost:3000 ...
start http://localhost:3000

echo.
echo All services are running in their own windows.
echo To stop services, close the respective windows or press Ctrl+C inside them.
echo.
if "%~1"=="" pause
goto menu

:run_tests
echo.
echo ======================================================================
echo   Running Tests...
echo ======================================================================
echo.
if exist "backend\.venv\Scripts\activate.bat" (
    echo [1/2] Running backend pytest...
    cd /d "%~dp0backend"
    call .venv\Scripts\activate.bat
    python -m pytest
    cd /d "%~dp0"
) else (
    echo [SKIP] Backend virtual environment not found.
)

if exist "frontend\package.json" (
    echo.
    echo [2/2] Running frontend build validation...
    cd /d "%~dp0frontend"
    call npm run build
    cd /d "%~dp0"
)

echo.
pause
goto menu

:end
echo Exiting TRACE Launcher.
exit /b 0
