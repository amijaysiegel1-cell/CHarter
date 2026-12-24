@echo off
rem Sets up CHarter: a private Python environment in .venv with everything it needs. Safe to run again.
rem   setup.bat /y    no questions (installs what is missing, makes no shortcut)
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
title CHarter setup
set "AUTO="
if /i "%~1"=="/y" set "AUTO=1"

if exist "qc\picker_model.pkl" goto :unpacked
echo CHarter's files aren't next to setup.bat. If you opened it from inside the zip, extract the whole
echo zip to a folder first, then run setup.bat from there.
goto :fail
:unpacked

rem ------------------------------------------------------------ Python 3.11
call :findpython
if defined PY goto :havepython
echo CHarter needs Python 3.11, which isn't on this PC.
where winget >nul 2>nul || goto :nopython
if defined AUTO goto :getpython
choice /m "Install Python 3.11 now (from python.org, with winget)"
if errorlevel 2 goto :nopython
:getpython
winget install --id Python.Python.3.11 -e --scope user --accept-source-agreements --accept-package-agreements
call :findpython
if defined PY goto :havepython
:nopython
echo Get Python 3.11 from https://www.python.org/downloads/release/python-3119/ and run setup.bat again.
goto :fail
:havepython

rem ------------------------------------------------------------ Microsoft's C++ runtime (PyTorch needs it)
if exist "%SystemRoot%\System32\vcruntime140_1.dll" if exist "%SystemRoot%\System32\msvcp140.dll" goto :haveruntime
echo.
echo Installing Microsoft's Visual C++ runtime ...
winget install --id Microsoft.VCRedist.2015+.x64 -e --accept-source-agreements --accept-package-agreements
:haveruntime

rem ------------------------------------------------------------ the private environment
if exist ".venv\Scripts\python.exe" goto :havevenv
echo Making the Python environment in .venv ...
%PY% -m venv .venv
if errorlevel 1 goto :fail
:havevenv
set "VPY=.venv\Scripts\python.exe"
"%VPY%" -m pip install --disable-pip-version-check --upgrade pip
if errorlevel 1 goto :fail

rem ------------------------------------------------------------ PyTorch: the build that fits the graphics card
set "TORCH=2.5.1"
set "TINDEX=cpu"
set "GPU="
for /f "tokens=* delims=" %%G in ('nvidia-smi --query-gpu^=name --format^=csv^,noheader 2^>nul') do if not defined GPU set "GPU=%%G"
if not defined GPU goto :torchcpu
set "TINDEX=cu124"
rem RTX 50 cards need a newer build
echo "%GPU%" | findstr /r /c:"RTX 50[0-9][0-9]" >nul
if errorlevel 1 goto :torchgpu
set "TORCH=2.7.1"
set "TINDEX=cu128"
:torchgpu
echo.
echo Found "%GPU%". Installing PyTorch for it, about 2.5 GB to download ...
goto :torch
:torchcpu
echo.
echo No NVIDIA graphics card found: installing the smaller, processor-only PyTorch, about 200 MB.
echo CHarter makes the same charts with it, but needs several minutes a song.
:torch
"%VPY%" -m pip install --disable-pip-version-check torch==%TORCH% torchaudio==%TORCH% --index-url https://download.pytorch.org/whl/%TINDEX%
if errorlevel 1 goto :fail

rem ------------------------------------------------------------ the rest
echo.
echo Installing the rest ...
"%VPY%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto :fail
"%VPY%" -m pip install --disable-pip-version-check --no-deps basic-pitch==0.4.0
if errorlevel 1 goto :fail
echo.
echo Getting Demucs, the model that splits songs into instruments ...
"%VPY%" -c "from qc import audio; audio._get_model('cpu')"
if errorlevel 1 echo It will be downloaded with your first song instead.

echo.
"%VPY%" -m qc.doctor
if errorlevel 1 goto :fail
if defined AUTO exit /b 0

echo.
choice /m "Put a CHarter Studio shortcut on the desktop"
if errorlevel 2 goto :done
powershell -NoProfile -ExecutionPolicy Bypass -Command "$d=(Get-Location).Path; $s=(New-Object -ComObject WScript.Shell).CreateShortcut([IO.Path]::Combine([Environment]::GetFolderPath('Desktop'),'CHarter Studio.lnk')); $s.TargetPath=[IO.Path]::Combine($d,'.venv\Scripts\pythonw.exe'); $s.Arguments='\"'+[IO.Path]::Combine($d,'studio\server.py')+'\"'; $s.WorkingDirectory=$d; $s.IconLocation=[IO.Path]::Combine($d,'studio\icon.ico'); $s.Save()"
:done
echo.
echo Done. Open "CHarter Studio.bat" for the app, or drag songs onto CHarter.bat.
pause
exit /b 0

:findpython
set "PY="
py -3.11 --version >nul 2>nul && set "PY=py -3.11" && exit /b 0
if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python311\python.exe"" && exit /b 0
python --version 2>nul | findstr /b /c:"Python 3.11" >nul && set "PY=python"
exit /b 0

:fail
echo.
echo Setup stopped because of the problem above. You can run setup.bat again after fixing it.
if not defined AUTO pause
exit /b 1
