@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [VisionAttend] Error: .venv\Scripts\python.exe not found.
    echo Create the Python 3.12 virtual environment and install requirements.txt first.
    exit /b 1
)

call ".venv\Scripts\activate.bat"
python main.py %*
endlocal
