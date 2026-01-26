#!/usr/bin/env bash
#
# EXECUTE PHASE A - RAG Paper Table 1 Reproduction
#
# This script triggers Phase A execution with pre-flight checks.
# It ensures all prerequisites are met before starting the expensive Modal evaluations.
#
# Usage:
#   ./extensions/tools/EXECUTE_PHASE_A.sh              # Run with checks
#   ./extensions/tools/EXECUTE_PHASE_A.sh --skip-checks  # Skip pre-flight checks
#   ./extensions/tools/EXECUTE_PHASE_A.sh --test        # Test mode (subset evaluation)
#

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
EXT_DIR="${ROOT_DIR}/extensions"
cd "${ROOT_DIR}"

# Parse arguments
SKIP_CHECKS=0
TEST_MODE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-checks)
            SKIP_CHECKS=1
            shift
            ;;
        --test)
            TEST_MODE=1
            shift
            ;;
        --help|-h)
            echo "Execute Phase A - RAG Paper Table 1 Reproduction"
            echo ""
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --skip-checks   Skip pre-flight checks"
            echo "  --test         Test mode (single subset evaluation)"
            echo "  --help         Show this help"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

echo -e "${BLUE}========================================================================${NC}"
echo -e "${BLUE}        RAG PAPER REPRODUCTION - PHASE A EXECUTION${NC}"
echo -e "${BLUE}========================================================================${NC}"
echo ""
echo "This script will reproduce Table 1 from the RAG paper."
echo ""
echo "Budget: ~\$12-15 on Modal"
echo "Duration: ~2-2.5 hours"
echo "Output: Table 1 with 8 evaluations + plots"
echo ""

# Pre-flight checks
if [[ "${SKIP_CHECKS}" -eq 0 ]]; then
    echo -e "${YELLOW}Running pre-flight checks...${NC}"
    echo ""

    # Check 1: Python version
    echo -n "Checking Python version... "
    PYTHON_VERSION=$(python --version 2>&1 | grep -oE '3\.[0-9]+')
    if [[ "$PYTHON_VERSION" == "3.11" ]] || [[ "$PYTHON_VERSION" == "3.10" ]]; then
        echo -e "${GREEN}✓ Python $PYTHON_VERSION${NC}"
    else
        echo -e "${RED}✗ Python $PYTHON_VERSION${NC}"
        echo -e "${RED}Error: Python 3.11 required (you have $PYTHON_VERSION)${NC}"
        exit 1
    fi

    # Check 2: Modal authentication
    echo -n "Checking Modal authentication... "
    if modal profile current &>/dev/null; then
        echo -e "${GREEN}✓ Authenticated${NC}"
    else
        echo -e "${RED}✗ Not authenticated${NC}"
        echo -e "${RED}Run: modal token new${NC}"
        exit 1
    fi

    # Check 3: Modal volumes
    echo -n "Checking Modal volumes... "
    VOLUMES_OK=1
    for vol in wiki-dpr-dataset hf-model-cache; do
        if ! modal volume ls "$vol" &>/dev/null; then
            echo -e "${RED}✗ Missing: $vol${NC}"
            VOLUMES_OK=0
        fi
    done
    if [[ $VOLUMES_OK -eq 1 ]]; then
        echo -e "${GREEN}✓ All volumes present${NC}"
    else
        echo -e "${RED}Run: modal run extensions/modal/modal_rag_eval.py::setup_all${NC}"
        exit 1
    fi

    # Check 4: Required Python packages
    echo -n "Checking Python packages... "
    PACKAGES_OK=1
    for pkg in matplotlib numpy modal; do
        if ! python -c "import $pkg" &>/dev/null; then
            echo -e "${RED}✗ Missing: $pkg${NC}"
            PACKAGES_OK=0
        fi
    done
    if [[ $PACKAGES_OK -eq 1 ]]; then
        echo -e "${GREEN}✓ All packages installed${NC}"
    else
        echo -e "${RED}Run: pip install matplotlib numpy modal${NC}"
        exit 1
    fi

    # Check 5: Scripts executable
    echo -n "Checking scripts... "
    if [[ -x "extensions/tools/run_phase_a.sh" && -x "extensions/tools/parse_results.py" && -x "extensions/tools/plot_results.py" ]]; then
        echo -e "${GREEN}✓ All scripts executable${NC}"
    else
        echo -e "${YELLOW}⚠ Making scripts executable${NC}"
        chmod +x extensions/tools/run_phase_a.sh extensions/tools/parse_results.py extensions/tools/plot_results.py
    fi

    echo ""
    echo -e "${GREEN}All pre-flight checks passed!${NC}"
    echo ""
fi

# Test mode
if [[ "${TEST_MODE}" -eq 1 ]]; then
    echo -e "${YELLOW}========================================================================${NC}"
    echo -e "${YELLOW}                        TEST MODE${NC}"
    echo -e "${YELLOW}========================================================================${NC}"
    echo ""
    echo "Running single subset evaluation (100 questions) to test setup."
    echo "Cost: ~\$0.10, Duration: ~2-3 min"
    echo ""

    read -p "Continue with test? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Cancelled."
        exit 0
    fi

    echo ""
    echo "Running test evaluation..."
    modal run extensions/modal/modal_rag_eval.py::run_e2e \
        --model facebook/rag-sequence-nq \
        --dataset biencoder-nq-dev \
        --max-questions 100

    echo ""
    echo -e "${GREEN}Test complete!${NC}"
    echo ""
    echo "Check results:"
    echo "  modal volume ls evaluation-results"
    echo "  modal volume get evaluation-results /results/ ./extensions/results/test_results/"
    echo ""
    echo "If test looks good, run full Phase A:"
    echo "  ./extensions/tools/EXECUTE_PHASE_A.sh"
    exit 0
fi

# Confirm execution
echo -e "${YELLOW}========================================================================${NC}"
echo -e "${YELLOW}                        READY TO EXECUTE${NC}"
echo -e "${YELLOW}========================================================================${NC}"
echo ""
echo "This will:"
echo "  1. Download and prepare 4 DPR datasets (local, ~10 min)"
echo "  2. Upload data to Modal (~1 min)"
echo "  3. Run 8 evaluations on Modal (~2 hours, ~\$12-15)"
echo "  4. Download and parse results (~2 min)"
echo "  5. Generate plots and tables"
echo ""
echo "Total cost: ~\$12-15"
echo "Total time: ~2-2.5 hours"
echo ""

read -p "Continue with full Phase A execution? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Cancelled."
    echo ""
    echo "To run later: ./extensions/tools/EXECUTE_PHASE_A.sh"
    exit 0
fi

echo ""
echo -e "${GREEN}========================================================================${NC}"
echo -e "${GREEN}                    STARTING PHASE A EXECUTION${NC}"
echo -e "${GREEN}========================================================================${NC}"
echo ""

# Execute Phase A
./extensions/tools/run_phase_a.sh

# Check if evaluations completed
METRICS_COUNT=$(find extensions/results/phase_a -maxdepth 2 -type f -name metrics.json 2>/dev/null | wc -l | tr -d ' ')

if [[ $METRICS_COUNT -eq 8 ]]; then
    echo ""
    echo -e "${GREEN}========================================================================${NC}"
    echo -e "${GREEN}                  EVALUATIONS COMPLETE (8/8)${NC}"
    echo -e "${GREEN}========================================================================${NC}"
    echo ""
else
    echo ""
    echo -e "${YELLOW}========================================================================${NC}"
    echo -e "${YELLOW}              PARTIAL RESULTS ($METRICS_COUNT/8)${NC}"
    echo -e "${YELLOW}========================================================================${NC}"
    echo ""
    echo "Some evaluations may still be running or failed."
    echo "Check Modal logs: modal app logs rag-evaluation"
    echo ""
fi

# Parse and visualize
echo "Parsing results and generating visualizations..."
echo ""

python extensions/tools/parse_results.py --markdown
python extensions/tools/plot_results.py

echo ""
echo -e "${GREEN}========================================================================${NC}"
echo -e "${GREEN}                    PHASE A COMPLETE${NC}"
echo -e "${GREEN}========================================================================${NC}"
echo ""
echo "Results location: extensions/results/phase_a/"
echo ""
echo "View results:"
echo "  cat extensions/results/phase_a/table1_results.md"
echo "  open extensions/results/phase_a/table1_comparison.png"
echo "  open extensions/results/phase_a/summary_grid.png"
echo ""
echo "Files created:"
echo "  - table1_results.json (structured data)"
echo "  - table1_results.md (formatted table)"
echo "  - table1_comparison.png/.pdf (main chart)"
echo "  - table1_delta.png (delta visualization)"
echo "  - summary_grid.png (comprehensive overview)"
echo ""
echo "Next steps:"
echo "  1. Review results in extensions/results/phase_a/"
echo "  2. Compare with paper Table 1"
echo "  3. Document any findings"
echo "  4. (Optional) Proceed to Phase B for finetuning"
echo ""
