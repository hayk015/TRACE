$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
if (-not (Test-Path '.env')) { Copy-Item '.env.example' '.env'; Write-Host 'Created .env. Review credentials before continuing.' -ForegroundColor Yellow }
docker compose up --build -d
docker compose ps
Write-Host 'TRACE: http://localhost:3000' -ForegroundColor Green
