@echo off
rem Raman unified control - first run creates .venv and installs requirements
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Creating virtual environment...
  python -m venv .venv || goto :error
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt || goto :error
)
.venv\Scripts\python -m raman %*
if errorlevel 1 pause
goto :eof
:error
echo Setup failed. Check that Python 3.10+ is installed and on PATH.
pause
