@echo off
REM Regenerate synthetic sample data, retrain baseline models, rebuild invalid example files.
cd /d "%~dp0"
if not exist "backend\.venv\Scripts\python.exe" (
    echo Virtual environment not found. Run setup.bat first.
    pause
    exit /b 1
)
backend\.venv\Scripts\python.exe scripts\generate_sample_data.py || (echo Data generation failed & pause & exit /b 1)
backend\.venv\Scripts\python.exe scripts\train_baseline.py || (echo Training failed & pause & exit /b 1)
backend\.venv\Scripts\python.exe scripts\make_invalid_examples.py || (echo Invalid examples failed & pause & exit /b 1)
echo.
echo Done. Models and datasets are in data\sample\
pause
