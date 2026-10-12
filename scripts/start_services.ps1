# TRACE Services Start Script
# Run from project root: powershell -ExecutionPolicy Bypass -File .\scripts\start_services.ps1

param(
    [switch]$BackendOnly,
    [switch]$FrontendOnly,
    [switch]$WorkerOnly
)

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$BackendDir = Join-Path $ProjectRoot "backend"
$FrontendDir = Join-Path $ProjectRoot "frontend"
$PostgresScript = Join-Path $PSScriptRoot "start_postgres.ps1"

# Clear any conflicting PYTHONPATH from previous sessions
Remove-Item env:PYTHONPATH -ErrorAction SilentlyContinue

function Write-Header {
    param([string]$Message)
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host "  $Message" -ForegroundColor Cyan
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host ""
}

function Test-Service {
    param(
        [string]$Name,
        [string]$HostName,
        [int]$Port
    )
    try {
        $tcp = New-Object System.Net.Sockets.TcpClient
        $connect = $tcp.BeginConnect($HostName, $Port, $null, $null)
        $success = $connect.AsyncWaitHandle.WaitOne(1500, $false)
        if ($success) {
            $tcp.EndConnect($connect)
            $tcp.Close()
            Write-Host "  [OK] $Name is running on port $Port" -ForegroundColor Green
            return $true
        } else {
            $tcp.Close()
            Write-Host "  [--] $Name is NOT running on port $Port" -ForegroundColor Yellow
            return $false
        }
    } catch {
        Write-Host "  [--] $Name is NOT running on port $Port" -ForegroundColor Yellow
        return $false
    }
}

# Check prerequisites
Write-Header "Checking Prerequisites"

$pgOk = Test-Service "PostgreSQL" "localhost" 5432
if (-not $pgOk -and (Test-Path $PostgresScript)) {
    try {
        & $PostgresScript
        $pgOk = Test-Service "PostgreSQL" "localhost" 5432
    } catch {
        # Optional local postgres
    }
}
$redisOk = Test-Service "Redis" "localhost" 6379
$ollamaOk = Test-Service "Ollama (Llama 3.1)" "localhost" 11434

$neoEnvPath = Join-Path $BackendDir ".env"
$neoEnvText = Get-Content $neoEnvPath -Raw -ErrorAction SilentlyContinue
if ($neoEnvText -match '(?m)^NEO4J_URI\s*=\s*neo4j\+s://') {
    Write-Host "  [OK] Neo4j Aura configured in backend/.env" -ForegroundColor Green
    $neoOk = $true
} else {
    $neoOk = Test-Service "Neo4j" "localhost" 7687
}

if (-not $pgOk) {
    Write-Host ""
    Write-Host "  [INFO] PostgreSQL is not running." -ForegroundColor DarkGray
    Write-Host "  TRACE will operate in Standalone Demo Mode with built-in scenario proofs." -ForegroundColor Cyan
    Write-Host ""
}
if (-not $redisOk) {
    Write-Host "  [INFO] Redis is not running; Taskiq background worker will be skipped." -ForegroundColor DarkGray
}

# Ensure env files exist
$backendEnvFile = Join-Path $BackendDir ".env"
$backendEnvExample = Join-Path $BackendDir ".env.example"
if (-not (Test-Path $backendEnvFile) -and (Test-Path $backendEnvExample)) {
    Copy-Item $backendEnvExample $backendEnvFile
    Write-Host "  Created backend/.env from .env.example" -ForegroundColor Green
}

$frontendEnvFile = Join-Path $FrontendDir ".env.local"
$frontendEnvExample = Join-Path $FrontendDir ".env.example"
if (-not (Test-Path $frontendEnvFile) -and (Test-Path $frontendEnvExample)) {
    Copy-Item $frontendEnvExample $frontendEnvFile
    Write-Host "  Created frontend/.env.local from .env.example" -ForegroundColor Green
}

# Start Backend API Server
if (-not $FrontendOnly -and -not $WorkerOnly) {
    Write-Header "Starting TRACE Backend API"
    $apiAlreadyRunning = Test-Service "TRACE Backend API" "127.0.0.1" 8000
    if ($apiAlreadyRunning) {
        Write-Host "  Backend API is already running on port 8000; skipping." -ForegroundColor Yellow
    } else {
        $backendVenv = Join-Path $BackendDir ".venv\Scripts\python.exe"
        if (-not (Test-Path $backendVenv)) {
            Write-Host "  [ERROR] Backend venv not found at $backendVenv" -ForegroundColor Red
            Write-Host "  Run: cd backend; python -m venv .venv; .venv\Scripts\activate; pip install -e .[dev]" -ForegroundColor Red
        } else {
            $backendCmd = "title TRACE Backend API (:8000) && cd /d `"$BackendDir`" && call .venv\Scripts\activate.bat && python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000"
            Start-Process -FilePath "cmd.exe" -ArgumentList "/k", $backendCmd -WorkingDirectory $BackendDir -WindowStyle Normal
            Write-Host "  Backend API process launched in a separate window." -ForegroundColor Green
        }
    }
}

# Start Task Worker (only when Redis is available)
if (-not $FrontendOnly -and -not $BackendOnly) {
    if ($redisOk) {
        Write-Header "Starting TRACE Task Worker"
        $backendVenv = Join-Path $BackendDir ".venv\Scripts\python.exe"
        if (Test-Path $backendVenv) {
            $workerCmd = "title TRACE Task Worker && cd /d `"$BackendDir`" && call .venv\Scripts\activate.bat && python -m taskiq worker app.workers.broker:broker"
            Start-Process -FilePath "cmd.exe" -ArgumentList "/k", $workerCmd -WorkingDirectory $BackendDir -WindowStyle Normal
            Write-Host "  Task worker started in a separate window." -ForegroundColor Green
        }
    }
}

# Start Frontend Dev Server
if (-not $BackendOnly -and -not $WorkerOnly) {
    Write-Header "Starting TRACE Frontend"
    $frontendAlreadyRunning = Test-Service "TRACE Frontend" "127.0.0.1" 3000
    if ($frontendAlreadyRunning) {
        Write-Host "  Frontend is already running on port 3000; skipping." -ForegroundColor Yellow
    } else {
        $nodeModules = Join-Path $FrontendDir "node_modules"
        if (-not (Test-Path $nodeModules)) {
            Write-Host "  node_modules not found. Running npm install..." -ForegroundColor Yellow
            Start-Process -FilePath "cmd.exe" -ArgumentList "/c", "cd /d `"$FrontendDir`" && npm install" -Wait
        }
        $frontendCmd = "title TRACE Frontend (:3000) && cd /d `"$FrontendDir`" && npm run dev"
        Start-Process -FilePath "cmd.exe" -ArgumentList "/k", $frontendCmd -WorkingDirectory $FrontendDir -WindowStyle Normal
        Write-Host "  Frontend dev server launched in a separate window." -ForegroundColor Green
    }
}

# Wait for services to respond
Write-Header "Verifying Service Availability"
Write-Host "  Waiting for services to become ready..." -ForegroundColor Gray

$backendReady = $false
$frontendReady = $false

for ($i = 1; $i -le 15; $i++) {
    Start-Sleep -Seconds 1
    if (-not $backendReady -and (-not $FrontendOnly)) {
        try {
            $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -TimeoutSec 1 -ErrorAction SilentlyContinue
            if ($resp.status -eq "healthy") {
                $backendReady = $true
                Write-Host "  [OK] Backend API is ready: http://localhost:8000" -ForegroundColor Green
            }
        } catch {}
    }
    if (-not $frontendReady -and (-not $BackendOnly)) {
        try {
            $tcp = New-Object System.Net.Sockets.TcpClient
            $conn = $tcp.BeginConnect("127.0.0.1", 3000, $null, $null)
            if ($conn.AsyncWaitHandle.WaitOne(500, $false)) {
                $tcp.EndConnect($conn)
                $tcp.Close()
                $frontendReady = $true
                Write-Host "  [OK] Frontend is ready:    http://localhost:3000" -ForegroundColor Green
            } else {
                $tcp.Close()
            }
        } catch {}
    }
    if ($backendReady -and $frontendReady) { break }
}

Write-Header "TRACE Services Status"
Write-Host "  Dashboard:     http://localhost:3000" -ForegroundColor White
Write-Host "  API:           http://localhost:8000" -ForegroundColor White
Write-Host "  API Docs:      http://localhost:8000/docs" -ForegroundColor White
Write-Host "  Health Check:  http://localhost:8000/health" -ForegroundColor White
Write-Host ""
Write-Host "  Both services are running in their own windows." -ForegroundColor Gray
Write-Host "  Close those windows or press Ctrl+C inside them to stop services." -ForegroundColor Yellow
Write-Host ""

# Open browser to dashboard
if (-not $BackendOnly) {
    Start-Process "http://localhost:3000"
}
