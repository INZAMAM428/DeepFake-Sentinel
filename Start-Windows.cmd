@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv || goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
echo Checking the model and example. First run downloads about 344 MB plus packages.
".venv\Scripts\python.exe" assets.py || goto failed
echo Open http://127.0.0.1:8003 when the server starts. Press Ctrl+C to stop.
".venv\Scripts\python.exe" app.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Check your Python 3.12 installation and internet connection for setup.
pause
exit /b 1
