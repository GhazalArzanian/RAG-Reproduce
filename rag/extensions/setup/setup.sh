#!/bin/bash
# RAG Reproduction Project - Quick Setup Script

set -e  # Exit on error

echo "=========================================="
echo "RAG Reproduction Project - Setup"
echo "=========================================="
echo

# Check Python version
echo "Checking Python version..."
if ! command -v python3.11 &> /dev/null; then
    echo "❌ Python 3.11 not found. Please install Python 3.11 or higher."
    echo "   Visit: https://www.python.org/downloads/"
    exit 1
fi

PYTHON_VERSION=$(python3.11 --version | awk '{print $2}')
echo "✓ Found Python $PYTHON_VERSION"
echo

# Create virtual environment
echo "Creating virtual environment..."
if [ -d "venv" ]; then
    echo "  Virtual environment already exists. Skipping..."
else
    python3.11 -m venv venv
    echo "✓ Virtual environment created"
fi
echo

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate
echo "✓ Virtual environment activated"
echo

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip -q
echo "✓ pip upgraded"
echo

# Install dependencies
echo "Installing dependencies..."
echo "  This may take a few minutes..."
if [ -f "requirements_remote.txt" ]; then
    pip install -r requirements_remote.txt -q
    echo "✓ Dependencies installed from requirements_remote.txt"
elif [ -f "requirements.txt" ]; then
    pip install -r requirements.txt -q
    echo "✓ Dependencies installed from requirements.txt"
else
    echo "❌ No requirements file found!"
    exit 1
fi
echo

# Create directory structure
echo "Creating directory structure..."
mkdir -p local/{datasets_cache,hf_cache,transformers_cache,data/dpr_data,eval,config}
echo "✓ Directory structure created"
echo

# Set up environment variables
echo "Setting up environment variables..."
cat > .env << 'EOF'
# RAG Reproduction Project - Environment Configuration
# Generated automatically by setup.sh

# HuggingFace datasets cache
HF_DATASETS_CACHE=./local/datasets_cache

# HuggingFace models cache
HF_HOME=./local/hf_cache

# Transformers cache
TRANSFORMERS_CACHE=./local/transformers_cache

# DPR data directory
DPR_DATA_DIR=./local/data/dpr_data
EOF
echo "✓ Environment configuration saved to .env"
echo

# Source environment variables
echo "Loading environment variables..."
set -a
source .env
set +a
echo "✓ Environment variables loaded"
echo

# Verify installation
echo "Verifying installation..."
python << 'EOF'
import sys
try:
    import torch
    import transformers
    import datasets
    import faiss
    print("✓ All core dependencies installed successfully")
    print(f"  - Python: {sys.version.split()[0]}")
    print(f"  - PyTorch: {torch.__version__}")
    print(f"  - Transformers: {transformers.__version__}")
    print(f"  - Datasets: {datasets.__version__}")
except ImportError as e:
    print(f"❌ Missing dependency: {e}")
    sys.exit(1)
EOF

if [ $? -eq 0 ]; then
    echo
    echo "=========================================="
    echo "✓ Setup completed successfully!"
    echo "=========================================="
    echo
    echo "Next steps:"
    echo "  1. Activate the environment:"
    echo "     source venv/bin/activate"
    echo
    echo "  2. Load environment variables:"
    echo "     set -a; source .env; set +a"
    echo
    echo "  3. Read the documentation:"
    echo "     - COLLABORATOR_SETUP.md - Getting started"
    echo "     - README_EVALUATION.md - Running evaluations"
    echo "     - SETUP_ENVIRONMENT.md - Advanced configuration"
    echo
    echo "  4. Run a test evaluation:"
    echo "     python eval_rag_subset.py --help"
    echo
else
    echo
    echo "=========================================="
    echo "❌ Setup encountered errors"
    echo "=========================================="
    echo
    echo "Please check the error messages above and:"
    echo "  1. Ensure Python 3.11+ is installed"
    echo "  2. Verify internet connection for package downloads"
    echo "  3. Check that you have write permissions in this directory"
    echo
    exit 1
fi
