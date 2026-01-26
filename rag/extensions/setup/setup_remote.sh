#!/usr/bin/env bash
# Quick setup script for remote execution

set -euo pipefail

echo "========================================"
echo "RAG Evaluation - Remote Setup"
echo "========================================"
echo ""

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Found Python $PYTHON_VERSION"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install requirements
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements_remote.txt

echo ""
echo "✓ Setup complete!"
echo ""
echo "Next steps:"
echo "  1. Activate environment: source venv/bin/activate"
echo "  2. Run retrieval eval: cd local/eval && ./run_eval_retrieval.sh"
echo "  3. Run E2E eval: cd local/eval && ./run_eval_e2e.sh"
echo ""
echo "For subset testing (lower memory):"
echo "  cd local/eval && ./run_eval_subset.sh"
echo ""
