@echo off
REM Starts the DriftGuard FastAPI backend on http://localhost:8000
cd /d "%~dp0backend"
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Run setup.bat first.
    pause
    exit /b 1
)
call .venv\Scripts\activate.bat
uvicorn app.main:app --reload --port 8000
