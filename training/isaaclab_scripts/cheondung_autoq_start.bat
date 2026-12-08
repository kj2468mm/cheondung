@echo off
rem Cheondung autoq launcher: starts the job queue runner and restarts it when it exits with an error.
rem Put a copy in the Windows Startup folder to start it at login (see the install line below).
rem A normal stop (scripts\autoq\STOP file or Ctrl+C) ends the loop; a crash restarts the runner after 10 s.
rem Install: Copy-Item C:\IsaacLab\scripts\cheondung_autoq_start.bat "$env:APPDATA\Microsoft\Windows\Start Menu\Programs\Startup\"
title cheondung autoq
cd /d C:\IsaacLab
:loop
uv run python scripts\cheondung_autoq.py
if %ERRORLEVEL%==0 goto end
echo [autoq launcher] runner exited with code %ERRORLEVEL%, restarting in 10 s
timeout /t 10 /nobreak >nul
goto loop
:end
echo [autoq launcher] runner stopped normally
pause
