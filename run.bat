@echo off
rem Double-click to start Origami Explorer. Installs everything first if needed.
setlocal
cd /d "%~dp0"
title Origami Explorer

".venv\Scripts\python.exe" -c "import numpy, h5py, matplotlib, networkx" >nul 2>nul
if errorlevel 1 (
    echo First run: installing. This can take a few minutes...
    call "%~dp0install.bat" --quiet
    if errorlevel 1 ( pause & exit /b 1 )
)

echo.
echo  Starting Origami Explorer at http://127.0.0.1:8503/ (or the free port shown below)
echo  Your browser opens automatically. Close this window to stop the app.
echo.
".venv\Scripts\python.exe" -m foldatlas.explorer --open
pause
