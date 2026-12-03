@echo off
REM One-time setup: creates the Python 3.11 virtual environment and installs all packages.
setlocal
cd /d "%~dp0"

echo === Checking Python 3.11 ===
py -3.11 --version || (
    echo Python 3.11 not found. Install it from https://www.python.org/downloads/ and re-run.
    pause
    exit /b 1
)

echo === Backend: creating virtual environment ===
cd backend
if not exist ".venv" py -3.11 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt || (echo Backend install failed & pause & exit /b 1)

echo === Backend: running tests ===
pytest -q || (echo Some backend tests failed & pause & exit /b 1)
call deactivate
cd ..

echo === Frontend: installing packages ===
cd frontend
call npm install || (echo Frontend install failed & pause & exit /b 1)
cd ..

echo.
echo Setup complete. Now run start-backend.bat and start-frontend.bat (in two windows).
pause
