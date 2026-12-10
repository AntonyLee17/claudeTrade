@echo off
chcp 65001 >nul
REM Otwiera panel claudeTrade w oknie aplikacji. Gdy bot nie dziala - najpierw go uruchamia
REM i czeka (do 3 minut), az panel odpowie - pierwszy start po aktualizacji trwa dluzej.
cd /d "%~dp0"
title claudeTrade
if not exist ".env" (
  echo.
  echo  Brak pliku .env w folderze:
  echo  %CD%
  echo.
  echo  Ikona wskazuje zly folder albo .env zniknal. Bot potrzebuje .env z tokenem Telegrama.
  echo  Otworz folder, w ktorym jest Twoj .env, wpisz tam w pasku adresu cmd i uruchom:
  echo      python main.py ikona
  echo.
  pause
  exit /b 1
)
curl -s -m 2 http://127.0.0.1:8765/api/ping >nul 2>&1
if not errorlevel 1 goto open
start "claudeTrade bot" /min start_bot.bat
echo Uruchamiam bota (sprawdzam aktualizacje)... to moze potrwac do 2-3 minut.
set /a n=0
:wait
timeout /t 3 >nul
curl -s -m 2 http://127.0.0.1:8765/api/ping >nul 2>&1
if not errorlevel 1 goto open
set /a n+=1
if %n% lss 60 goto wait
echo.
echo  Bot nie wystartowal w 3 minuty. Otworz zminimalizowane okno "claudeTrade bot"
echo  na pasku zadan i zobacz, jaki blad pokazuje.
echo.
pause
exit /b 1
:open
start "" msedge --app=http://127.0.0.1:8765 --window-size=1450,920
if errorlevel 1 start "" http://127.0.0.1:8765
