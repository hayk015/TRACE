@echo off
title TRACE - Share Model Online (Vercel Tunnel)
cd /d "%~dp0"

echo ======================================================================
echo   TRACE - Free Online Tunnel for Vercel
echo ======================================================================
echo.
echo This tool exposes your local TRACE backend and fine-tuned model
echo running on your RTX A2000 GPU to the internet over secure HTTPS.
echo.
echo Requirements:
echo   - run.bat must be running (Option 1) so port 8000 and 8001 are live.
echo.
echo Starting secure tunnel...
echo ======================================================================
echo.
echo Look for the public URL ending with: .trycloudflare.com
echo Copy that URL and paste it as BACKEND_API_URL in your Vercel project!
echo.
echo ======================================================================
echo.

"%~dp0cloudflared.exe" tunnel --url http://127.0.0.1:8000
pause
