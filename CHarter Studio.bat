@echo off
rem Opens CHarter Studio: your chart library, the track editor and the prompt box, in an app window.
rem It closes by itself shortly after you close the app window (unless songs are still being charted).
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" goto :go
echo CHarter isn't set up yet. Run setup.bat first: it installs everything CHarter needs.
pause
exit /b 1
:go
start "" ".venv\Scripts\pythonw.exe" "%~dp0studio\server.py"
