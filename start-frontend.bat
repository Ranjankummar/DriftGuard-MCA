@echo off
REM Starts the DriftGuard React frontend on http://localhost:5173
cd /d "%~dp0frontend"
if not exist "node_modules" (
    echo node_modules not found. Run setup.bat first.
    pause
    exit /b 1
)
npm run dev
