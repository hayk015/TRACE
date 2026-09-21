# Start the project-local PostgreSQL instance used by TRACE.
# Run from the project root or from any directory:
#   .\scripts\start_postgres.ps1

param(
    [int]$Port = 5432,
    [string]$DatabaseName = "trace_db"
)

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$LocalRoot = Join-Path $ProjectRoot ".local"
$PgRoot = Join-Path $LocalRoot "postgresql-16-portable\pgsql"
$Bin = Join-Path $PgRoot "bin"
$DataDir = Join-Path $LocalRoot "postgres-data"
$LogFile = Join-Path $LocalRoot "postgres.log"

$InitDb = Join-Path $Bin "initdb.exe"
$PgCtl = Join-Path $Bin "pg_ctl.exe"
$PgReady = Join-Path $Bin "pg_isready.exe"
$Psql = Join-Path $Bin "psql.exe"
$CreateDb = Join-Path $Bin "createdb.exe"

if (-not (Test-Path (Join-Path $Bin "postgres.exe"))) {
    throw "Project-local PostgreSQL is not installed. Expected: $PgRoot"
}

New-Item -ItemType Directory -Force -Path $LocalRoot | Out-Null

if (-not (Test-Path (Join-Path $DataDir "PG_VERSION"))) {
    New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
    & $InitDb -D $DataDir -U postgres -A trust --encoding=UTF8 --locale=C
    if ($LASTEXITCODE -ne 0) {
        throw "PostgreSQL initialization failed with exit code $LASTEXITCODE"
    }
}

& $PgReady -h 127.0.0.1 -p $Port -U postgres *> $null
if ($LASTEXITCODE -ne 0) {
    & $PgCtl -D $DataDir -l $LogFile -o "-h 127.0.0.1 -p $Port" start
    if ($LASTEXITCODE -ne 0) {
        throw "PostgreSQL could not start. See $LogFile"
    }
}

$Ready = $false
for ($Attempt = 0; $Attempt -lt 20; $Attempt++) {
    & $PgReady -h 127.0.0.1 -p $Port -U postgres *> $null
    if ($LASTEXITCODE -eq 0) {
        $Ready = $true
        break
    }
    Start-Sleep -Seconds 1
}
if (-not $Ready) {
    throw "PostgreSQL did not become ready on 127.0.0.1:$Port. See $LogFile"
}

& $Psql -h 127.0.0.1 -p $Port -U postgres -d postgres -c "ALTER USER postgres WITH PASSWORD 'postgres';" *> $null
$Exists = ((& $Psql -h 127.0.0.1 -p $Port -U postgres -d postgres -tAc "SELECT 1 FROM pg_database WHERE datname='$DatabaseName'") -join "").Trim()
if ($Exists -ne "1") {
    & $CreateDb -h 127.0.0.1 -p $Port -U postgres $DatabaseName
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create PostgreSQL database '$DatabaseName'"
    }
}

& $Psql -h 127.0.0.1 -p $Port -U postgres -d $DatabaseName -c 'CREATE EXTENSION IF NOT EXISTS "uuid-ossp"; CREATE EXTENSION IF NOT EXISTS pg_trgm;' *> $null
if ($LASTEXITCODE -ne 0) {
    throw "Could not enable TRACE PostgreSQL extensions"
}

Write-Host "[OK] PostgreSQL is ready on 127.0.0.1:$Port" -ForegroundColor Green
Write-Host "[OK] Database '$DatabaseName' is ready" -ForegroundColor Green
