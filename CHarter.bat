@echo off
rem Double-click to pick songs, or drag songs (or a folder of songs) onto this launcher.
setlocal
if exist "%~dp0.venv\Scripts\python.exe" goto :go
echo CHarter isn't set up yet. Run setup.bat first: it installs everything CHarter needs.
pause
exit /b 1
:go
"%~dp0.venv\Scripts\python.exe" "%~dp0quick_charter.py" %*
echo.
pause
