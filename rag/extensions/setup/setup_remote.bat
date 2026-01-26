@echo off
REM Quick setup script for Modal cloud execution (Windows)

echo ========================================
echo RAG Evaluation - Modal Setup (Windows)
echo ========================================
echo.

REM Check Python version
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python not found. Please install Python 3.11
    exit /b 1
)

for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYTHON_VERSION=%%i
echo [OK] Found Python %PYTHON_VERSION%

REM Create virtual environment if it doesn't exist
if not exist "venv\" (
    echo Creating virtual environment...
    python -m venv venv
    echo [OK] Virtual environment created
) else (
    echo [OK] Virtual environment already exists
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Install Modal and minimal dependencies
echo Installing Modal and dependencies...
python -m pip install --upgrade pip
pip install modal

echo.
echo Authenticating with Modal...
echo Run: modal token new
echo.

echo.
echo [OK] Setup complete!
echo.
echo Next steps:
echo   1. Authenticate Modal (if not done): modal token new
echo   2. One-time setup (~90-120 min): modal run modal_rag_eval.py::setup_all
echo   3. Run E2E evaluation: modal run modal_rag_eval.py::run_e2e --model facebook/rag-sequence-nq --dataset biencoder-nq-dev
echo   4. Run retrieval evaluation: modal run modal_rag_eval.py::run_retrieval --model facebook/rag-sequence-nq --dataset biencoder-nq-dev --k 1
echo   5. Download results: modal volume get evaluation-results /results/ ./results/
echo.
echo Note: This Windows setup is for triggering Modal cloud execution only.
echo       For local evaluation, use Linux/macOS or WSL.
echo.
