@echo off
rem Cai autolabel tren Windows: tu chon torch GPU (CUDA) hoac CPU. Tham so them: --cpu, --venv, --download-models
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 install.py %*
) else (
  python install.py %*
)
if errorlevel 1 (
  echo.
  echo [LOI] Cai dat that bai. Can Python ^>= 3.10 tu python.org ^(tick "Add python.exe to PATH"^).
  pause
  exit /b 1
)
