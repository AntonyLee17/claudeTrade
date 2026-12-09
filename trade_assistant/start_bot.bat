@echo off
REM Uruchamia bota: odpowiedzi w Telegramie + newsy co 5 minut.
REM Zostaw to okno otwarte. Zamkniecie okna = wylaczenie bota.
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
title claudeTrade bot
:start
python main.py serve
echo.
echo Bot zatrzymal sie. Ponowne uruchomienie za 30 sekund (zamknij okno, aby wylaczyc)...
timeout /t 30 >nul
goto start
