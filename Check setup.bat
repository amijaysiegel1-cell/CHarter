@echo off
rem Says what CHarter needs and what is missing on this PC.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto :go
echo CHarter isn't set up yet. Run setup.bat first.
pause
exit /b 1
:go
".venv\Scripts\python.exe" -m qc.doctor
echo.
pause
