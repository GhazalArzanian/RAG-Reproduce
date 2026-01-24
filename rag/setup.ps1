# RAG Reproduction Project - Quick Setup Script (PowerShell)
# Usage: .\setup.ps1

# Error handling - stop on errors
$ErrorActionPreference = "Stop"

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "RAG Reproduction Project - Setup" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host ""

# Check Python version
Write-Host "Checking Python version..."
try {
    $pythonCmd = Get-Command python3.11 -ErrorAction SilentlyContinue
    if (-not $pythonCmd) {
        $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
        if ($pythonCmd) {
            $versionOutput = & python --version 2>&1
            if ($versionOutput -notmatch "3\.11") {
                throw "Python 3.11 required"
            }
            $pythonExe = "python"
        } else {
            throw "Python not found"
        }
    } else {
        $pythonExe = "python3.11"
    }
    
    $pythonVersion = (& $pythonExe --version 2>&1) -replace "Python ", ""
    Write-Host "✓ Found Python $pythonVersion" -ForegroundColor Green
    Write-Host ""
} catch {
    Write-Host "❌ Python 3.11 not found. Please install Python 3.11 or higher." -ForegroundColor Red
    Write-Host "   Visit: https://www.python.org/downloads/" -ForegroundColor Yellow
    exit 1
}

# Create virtual environment
Write-Host "Creating virtual environment..."
if (Test-Path "venv") {
    Write-Host "  Virtual environment already exists. Skipping..." -ForegroundColor Yellow
} else {
    & $pythonExe -m venv venv
    if ($LASTEXITCODE -ne 0) {
        Write-Host "❌ Failed to create virtual environment" -ForegroundColor Red
        exit 1
    }
    Write-Host "✓ Virtual environment created" -ForegroundColor Green
}
Write-Host ""

# Activate virtual environment
Write-Host "Activating virtual environment..."
$activateScript = ".\venv\Scripts\Activate.ps1"
if (Test-Path $activateScript) {
    & $activateScript
    Write-Host "✓ Virtual environment activated" -ForegroundColor Green
} else {
    Write-Host "❌ Activation script not found at $activateScript" -ForegroundColor Red
    exit 1
}
Write-Host ""

# Upgrade pip
Write-Host "Upgrading pip..."
& python -m pip install --upgrade pip --quiet
if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ pip upgraded" -ForegroundColor Green
} else {
    Write-Host "⚠ pip upgrade had issues, continuing..." -ForegroundColor Yellow
}
Write-Host ""

# Install dependencies
Write-Host "Installing dependencies..."
Write-Host "  This may take a few minutes..." -ForegroundColor Yellow
if (Test-Path "requirements_remote.txt") {
    & pip install -r requirements_remote.txt --quiet
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✓ Dependencies installed from requirements_remote.txt" -ForegroundColor Green
    } else {
        Write-Host "❌ Failed to install dependencies from requirements_remote.txt" -ForegroundColor Red
        exit 1
    }
} elseif (Test-Path "requirements.txt") {
    & pip install -r requirements.txt --quiet
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✓ Dependencies installed from requirements.txt" -ForegroundColor Green
    } else {
        Write-Host "❌ Failed to install dependencies from requirements.txt" -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "❌ No requirements file found!" -ForegroundColor Red
    exit 1
}
Write-Host ""

# Create directory structure
Write-Host "Creating directory structure..."
$directories = @(
    "local\datasets_cache",
    "local\hf_cache",
    "local\transformers_cache",
    "local\data\dpr_data",
    "local\eval",
    "local\config"
)

foreach ($dir in $directories) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
}
Write-Host "✓ Directory structure created" -ForegroundColor Green
Write-Host ""

# Set up environment variables
Write-Host "Setting up environment variables..."
$envContent = @"
# RAG Reproduction Project - Environment Configuration
# Generated automatically by setup.ps1

# HuggingFace datasets cache
HF_DATASETS_CACHE=./local/datasets_cache

# HuggingFace models cache
HF_HOME=./local/hf_cache

# Transformers cache
TRANSFORMERS_CACHE=./local/transformers_cache

# DPR data directory
DPR_DATA_DIR=./local/data/dpr_data
"@

Set-Content -Path ".env" -Value $envContent
Write-Host "✓ Environment configuration saved to .env" -ForegroundColor Green
Write-Host ""

# Load environment variables
Write-Host "Loading environment variables..."
if (Test-Path ".env") {
    Get-Content ".env" | ForEach-Object {
        if ($_ -match "^\s*#" -or $_ -match "^\s*$") {
            return
        }
        $name, $value = $_ -split "=", 2
        if ($name -and $value) {
            [Environment]::SetEnvironmentVariable($name.Trim(), $value.Trim(), "Process")
        }
    }
    Write-Host "✓ Environment variables loaded" -ForegroundColor Green
} else {
    Write-Host "⚠ .env file not found, skipping..." -ForegroundColor Yellow
}
Write-Host ""

# Verify installation
Write-Host "Verifying installation..."
$verifyScript = @"
import sys
try:
    import torch
    import transformers
    import datasets
    import faiss
    print('✓ All core dependencies installed successfully')
    print(f'  - Python: {sys.version.split()[0]}')
    print(f'  - PyTorch: {torch.__version__}')
    print(f'  - Transformers: {transformers.__version__}')
    print(f'  - Datasets: {datasets.__version__}')
except ImportError as e:
    print(f'❌ Missing dependency: {e}')
    sys.exit(1)
"@

$verifyResult = $verifyScript | & python -
$verifySuccess = $LASTEXITCODE -eq 0

if ($verifySuccess) {
    Write-Host ""
    Write-Host "==========================================" -ForegroundColor Green
    Write-Host "✓ Setup completed successfully!" -ForegroundColor Green
    Write-Host "==========================================" -ForegroundColor Green
    Write-Host ""
    Write-Host "Next steps:" -ForegroundColor Cyan
    Write-Host "  1. Activate the environment:" -ForegroundColor White
    Write-Host "     .\venv\Scripts\Activate.ps1" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "  2. Load environment variables:" -ForegroundColor White
    Write-Host "     Get-Content .env | ForEach-Object {" -ForegroundColor Yellow
    Write-Host "         if (`$_ -match '^[^#]') {" -ForegroundColor Yellow
    Write-Host "             `$name, `$value = `$_ -split '=', 2" -ForegroundColor Yellow
    Write-Host "             [Environment]::SetEnvironmentVariable(`$name, `$value, 'Process')" -ForegroundColor Yellow
    Write-Host "         }" -ForegroundColor Yellow
    Write-Host "     }" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "  3. Read the documentation:" -ForegroundColor White
    Write-Host "     - COLLABORATOR_SETUP.md - Getting started" -ForegroundColor Yellow
    Write-Host "     - README_EVALUATION.md - Running evaluations" -ForegroundColor Yellow
    Write-Host "     - SETUP_ENVIRONMENT.md - Advanced configuration" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "  4. Run a test evaluation:" -ForegroundColor White
    Write-Host "     python eval_rag_subset.py --help" -ForegroundColor Yellow
    Write-Host ""
} else {
    Write-Host ""
    Write-Host "==========================================" -ForegroundColor Red
    Write-Host "❌ Setup encountered errors" -ForegroundColor Red
    Write-Host "==========================================" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please check the error messages above and:" -ForegroundColor Yellow
    Write-Host "  1. Ensure Python 3.11+ is installed" -ForegroundColor White
    Write-Host "  2. Verify internet connection for package downloads" -ForegroundColor White
    Write-Host "  3. Check that you have write permissions in this directory" -ForegroundColor White
    Write-Host "  4. Try running PowerShell as Administrator if permission errors occur" -ForegroundColor White
    Write-Host ""
    exit 1
}
