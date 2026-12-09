@echo off
cd /d "%~dp0"
python --version >nul 2>&1 || (
    echo Python is not on PATH. Install Python 3.11+ and tick "Add Python to PATH".
    pause
    exit /b 1
)
if not exist .venv (
    echo Creating virtual environment...
    python -m venv .venv
)
call .venv\Scripts\activate
pip install -r requirements.txt || (
    echo Dependency installation failed.
    pause
    exit /b 1
)
streamlit run app.py
pause
