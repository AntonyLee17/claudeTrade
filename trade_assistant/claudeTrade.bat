@echo off
REM Otwiera panel claudeTrade w oknie aplikacji. Gdy bot nie dziala - najpierw go uruchamia.
cd /d "%~dp0"
curl -s -m 2 http://127.0.0.1:8765/api/ping >nul 2>&1
if errorlevel 1 (
  start "claudeTrade bot" /min start_bot.bat
  echo Uruchamiam bota...
  timeout /t 15 >nul
)
start "" msedge --app=http://127.0.0.1:8765 --window-size=1450,920
if errorlevel 1 start "" http://127.0.0.1:8765
