# TRACE Services Start Script
# Run this from the project root: .\scripts\start_services.ps1

param(
    [switch]$BackendOnly,
    [switch]$FrontendOnly,
    [switch]$WorkerOnly
)

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$BackendDir = Join-Path $ProjectRoot "backend"
$FrontendDir = Join-Path $ProjectRoot "frontend"
$PostgresScript = Join-Path $PSScriptRoot "start_postgres.ps1"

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
        $tcp.Connect($HostName, $Port)
        $tcp.Close()
        Write-Host "  [OK] $Name is running on port $Port" -ForegroundColor Green
        return $true
    } catch {
        Write-Host "  [!!] $Name is NOT running on port $Port" -ForegroundColor Red
        return $false
    }
}

# Check prerequisites
Write-Header "Checking Prerequisites"

$pgOk = Test-Service "PostgreSQL" "localhost" 5432
if (-not $pgOk -and (Test-Path $PostgresScript)) {
    Write-Host "  -> Starting TRACE's project-local PostgreSQL instance..." -ForegroundColor Yellow
    try {
        & $PostgresScript
        $pgOk = Test-Service "PostgreSQL" "localhost" 5432
    } catch {
        Write-Host "  [!!] Project-local PostgreSQL could not start: $($_.Exception.Message)" -ForegroundColor Red
    }
}
$redisOk = Test-Service "Redis" "localhost" 6379
$ollamaOk = Test-Service "Ollama (Llama 3.1)" "localhost" 11434
$ollamaCommand = Get-Command ollama -ErrorAction SilentlyContinue
$ollamaExecutable = if ($ollamaCommand) { $ollamaCommand.Source } else {
    @(
        (Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"),
        (Join-Path $env:ProgramFiles "Ollama\ollama.exe")
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $ollamaOk -and $ollamaExecutable) {
    Write-Host "  -> Starting Ollama..." -ForegroundColor Yellow
    Start-Process -FilePath $ollamaExecutable -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 2
    $ollamaOk = Test-Service "Ollama (Llama 3.1)" "localhost" 11434
}
$neoEnvPath = Join-Path $BackendDir ".env"
$neoEnvText = Get-Content $neoEnvPath -Raw -ErrorAction SilentlyContinue
if ($neoEnvText -match '(?m)^NEO4J_URI\s*=\s*neo4j\+s://') {
    Write-Host "  [OK] Neo4j Aura configured in backend/.env" -ForegroundColor Green
    $neoOk = $true
} else {
    $neoOk = Test-Service "Neo4j" "localhost" 7687
}

if (-not $pgOk) {
    Write-Host "  -> Start PostgreSQL before running TRACE." -ForegroundColor Yellow
}
if (-not $redisOk) {
    Write-Host "  -> Start Redis (or Memurai) before running TRACE." -ForegroundColor Yellow
}
if (-not $ollamaOk) {
    Write-Host "  -> Start Ollama and make sure llama3.1 is installed: ollama pull llama3.1; ollama serve" -ForegroundColor Yellow
}
if (-not $neoOk) {
    Write-Host "  -> Start Neo4j before running TRACE (optional for MVP)." -ForegroundColor Yellow
}

if (-not $pgOk) {
    Write-Host ""
    Write-Host "  [NOTE] PostgreSQL is not active." -ForegroundColor Yellow
    Write-Host "  TRACE may operate in Standalone Demo Mode with built-in scenario proofs." -ForegroundColor Cyan
    Write-Host ""
}
if (-not $redisOk) {
    Write-Host ""
    Write-Host "  [NOTE] Redis is not active; the background task worker will be skipped." -ForegroundColor Yellow
    Write-Host ""
}

# Start Backend API Server
if (-not $FrontendOnly -and -not $WorkerOnly) {
    Write-Header "Starting TRACE Backend API"
    $apiAlreadyRunning = Test-Service "TRACE Backend API" "127.0.0.1" 8000
    if ($apiAlreadyRunning) {
        Write-Host "  Backend API is already running; skipping duplicate startup." -ForegroundColor Yellow
    } else {
        $backendEnv = Join-Path $BackendDir ".venv\Scripts\python.exe"
        $runtimePython = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
        $pythonExecutable = $backendEnv
        $backendSitePackages = Join-Path $BackendDir ".venv\Lib\site-packages"
        $venvConfig = Join-Path $BackendDir ".venv\pyvenv.cfg"
        if (Test-Path $runtimePython) {
            $pythonExecutable = $runtimePython
        } elseif ((Test-Path $venvConfig) -and ((Get-Content $venvConfig -Raw) -match '(?m)^home\s*=\s*(.+)$')) {
            $venvBasePython = Join-Path $Matches[1].Trim() "python.exe"
            if (-not (Test-Path $venvBasePython)) {
                $pythonExecutable = $runtimePython
            }
        }
        if (-not (Test-Path $pythonExecutable) -and (Test-Path $runtimePython)) {
            $pythonExecutable = $runtimePython
        }
        if (Test-Path $pythonExecutable) {
            if ($pythonExecutable -eq $runtimePython -and (Test-Path $backendSitePackages)) {
                $env:PYTHONPATH = $backendSitePackages
            }
            $backendLogDir = Join-Path $ProjectRoot ".local"
            New-Item -ItemType Directory -Force -Path $backendLogDir | Out-Null
            $backendStdout = Join-Path $backendLogDir "backend.out.log"
            $backendStderr = Join-Path $backendLogDir "backend.err.log"
            Start-Process -FilePath $pythonExecutable -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000" -WorkingDirectory $BackendDir -WindowStyle Normal -RedirectStandardOutput $backendStdout -RedirectStandardError $backendStderr
            Write-Host "  Backend API started at http://localhost:8000" -ForegroundColor Green
            Write-Host "  API Docs at http://localhost:8000/docs" -ForegroundColor Green
            Write-Host "  Backend logs: $backendStdout" -ForegroundColor DarkGray
        } else {
            Write-Host "  Python venv not found. Run: cd backend && python -m venv .venv && .venv\Scripts\activate && pip install -e ." -ForegroundColor Red
        }
    }
}

# Start Task Worker (only when Redis is available)
if (-not $FrontendOnly -and -not $BackendOnly) {
    if ($redisOk) {
        Write-Header "Starting TRACE Task Worker"
        $backendEnv = Join-Path $BackendDir ".venv\Scripts\python.exe"
        if (Test-Path $backendEnv) {
            Start-Process -FilePath $backendEnv -ArgumentList "-m", "taskiq", "worker", "app.workers.broker:broker" -WorkingDirectory $BackendDir -WindowStyle Normal
            Write-Host "  Task worker started" -ForegroundColor Green
        } else {
            Write-Host "  Python venv not found." -ForegroundColor Red
        }
    } else {
        Write-Host "  [SKIP] Skipping Taskiq worker (Redis not running)" -ForegroundColor Yellow
    }
}

# Start Frontend Dev Server
if (-not $BackendOnly -and -not $WorkerOnly) {
    Write-Header "Starting TRACE Frontend"
    $npmPath = (Get-Command npm -ErrorAction SilentlyContinue).Source
    if ($npmPath) {
        Start-Process -FilePath "cmd.exe" -ArgumentList "/c", "npm run dev" -WorkingDirectory $FrontendDir -WindowStyle Normal
        Write-Host "  Frontend started at http://localhost:3000" -ForegroundColor Green
    } else {
        Write-Host "  npm not found. Install Node.js 18.17+." -ForegroundColor Red
    }
}

Write-Header "TRACE Services Started"
Write-Host "  Dashboard:    http://localhost:3000" -ForegroundColor White
Write-Host "  API:          http://localhost:8000" -ForegroundColor White
Write-Host "  API Docs:     http://localhost:8000/docs" -ForegroundColor White
Write-Host "  Neo4j:        configured through backend/.env" -ForegroundColor White
Write-Host ""
Write-Host "  Press Ctrl+C in each window to stop services." -ForegroundColor Yellow
Write-Host ""
