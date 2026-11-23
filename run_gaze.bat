@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python not found. Please install Python 3.11 first.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  python -m venv .venv
  if errorlevel 1 (pause & exit /b 1)
)
if not exist ".venv\.deps_ok" (
  echo Installing dependencies, first run may take a few minutes...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip -q
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt -q -i https://pypi.tuna.tsinghua.edu.cn/simple
  if errorlevel 1 (echo Install failed. & pause & exit /b 1)
  echo ok > ".venv\.deps_ok"
)
".venv\Scripts\python.exe" gaze_control.py %*
pause