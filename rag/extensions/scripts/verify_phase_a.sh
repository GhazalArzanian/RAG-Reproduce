#!/bin/bash
# Phase A Verification Script
# Tests that all critical fixes have been applied correctly

set -e  # Exit on any error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
EXT_DIR="${ROOT_DIR}/extensions"
cd "${ROOT_DIR}"

echo "======================================"
echo "Phase A Verification Script"
echo "======================================"
echo ""

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Track failures
FAILURES=0

# 1. Check Python environment
echo "1. Checking Python environment..."
if python --version 2>&1 | grep -q "3.11"; then
    echo -e "${GREEN}✓ Python 3.11 detected${NC}"
else
    echo -e "${YELLOW}⚠️  Python 3.11 not detected (current: $(python --version))${NC}"
    echo "   Note: Python 3.11 is recommended but not strictly required"
fi

# Check datasets version
if pip show datasets 2>/dev/null | grep -q "Version: 3.6.0"; then
    echo -e "${GREEN}✓ datasets==3.6.0 installed${NC}"
else
    echo -e "${RED}❌ datasets==3.6.0 not found${NC}"
    echo "   Run: pip install datasets==3.6.0"
    FAILURES=$((FAILURES + 1))
fi

# Check PyYAML
if python -c "import yaml" 2>/dev/null; then
    echo -e "${GREEN}✓ PyYAML installed${NC}"
else
    echo -e "${RED}❌ PyYAML not installed${NC}"
    echo "   Run: pip install pyyaml"
    FAILURES=$((FAILURES + 1))
fi

echo ""

# 2. Verify configuration files exist
echo "2. Checking configuration files..."
if [ -f "extensions/config/local.yaml" ]; then
    echo -e "${GREEN}✓ extensions/config/local.yaml exists${NC}"
else
    echo -e "${RED}❌ extensions/config/local.yaml missing${NC}"
    FAILURES=$((FAILURES + 1))
fi

if [ -f "extensions/config/modal.yaml" ]; then
    echo -e "${GREEN}✓ extensions/config/modal.yaml exists${NC}"
else
    echo -e "${RED}❌ extensions/config/modal.yaml missing${NC}"
    FAILURES=$((FAILURES + 1))
fi

echo ""

# 3. Check run_eval.py exists and is executable
echo "3. Checking unified wrapper..."
if [ -f "extensions/tools/run_eval.py" ]; then
    echo -e "${GREEN}✓ extensions/tools/run_eval.py exists${NC}"
    if [ -x "extensions/tools/run_eval.py" ]; then
        echo -e "${GREEN}✓ extensions/tools/run_eval.py is executable${NC}"
    else
        echo -e "${YELLOW}⚠️  extensions/tools/run_eval.py not executable (fixing...)${NC}"
        chmod +x extensions/tools/run_eval.py
    fi
else
    echo -e "${RED}❌ extensions/tools/run_eval.py missing${NC}"
    FAILURES=$((FAILURES + 1))
fi

echo ""

# 4. Verify generation parameter fixes
echo "4. Verifying generation parameter fixes..."

# Check eval_rag.py (ignore comment lines)
if grep "bad_words_ids" eval_rag.py | grep -v "#" | grep -q .; then
    echo -e "${RED}❌ bad_words_ids still in active code in eval_rag.py${NC}"
    FAILURES=$((FAILURES + 1))
else
    echo -e "${GREEN}✓ bad_words_ids removed from eval_rag.py${NC}"
fi

if grep -q "min_length.*default=5" eval_rag.py || grep -q "min_length=5" eval_rag.py; then
    echo -e "${GREEN}✓ min_length set to 5 in eval_rag.py${NC}"
else
    echo -e "${RED}❌ min_length not set to 5 in eval_rag.py${NC}"
    FAILURES=$((FAILURES + 1))
fi

if grep -q "seed" eval_rag.py; then
    echo -e "${GREEN}✓ seed parameter added to eval_rag.py${NC}"
else
    echo -e "${YELLOW}⚠️  seed parameter not found in eval_rag.py${NC}"
fi

# Check modal_rag_eval.py
if grep -q "bad_words_ids" extensions/modal/modal_rag_eval.py 2>/dev/null; then
    # Check if it's in a comment (which is OK)
    if grep "bad_words_ids" extensions/modal/modal_rag_eval.py | grep -q "#.*bad_words_ids"; then
        echo -e "${GREEN}✓ bad_words_ids removed from extensions/modal/modal_rag_eval.py (comment only)${NC}"
    else
        echo -e "${RED}❌ bad_words_ids still active in extensions/modal/modal_rag_eval.py${NC}"
        FAILURES=$((FAILURES + 1))
    fi
else
    echo -e "${GREEN}✓ bad_words_ids removed from extensions/modal/modal_rag_eval.py${NC}"
fi

echo ""

# 5. Check datasets version in requirements
echo "5. Checking requirements files..."
if grep -q "datasets==3.6.0" requirements.txt; then
    echo -e "${GREEN}✓ datasets==3.6.0 in requirements.txt${NC}"
else
    echo -e "${RED}❌ datasets version incorrect in requirements.txt${NC}"
    FAILURES=$((FAILURES + 1))
fi

if grep -q "datasets==3.6.0" extensions/requirements/requirements_frozen.txt 2>/dev/null; then
    echo -e "${GREEN}✓ datasets==3.6.0 in extensions/requirements/requirements_frozen.txt${NC}"
else
    echo -e "${YELLOW}⚠️  extensions/requirements/requirements_frozen.txt not found or incorrect${NC}"
fi

echo ""

# 6. Check documentation
echo "6. Checking documentation..."
if [ -f "extensions/docs/LOCAL_VS_MODAL.md" ]; then
    echo -e "${GREEN}✓ extensions/docs/LOCAL_VS_MODAL.md exists${NC}"
else
    echo -e "${YELLOW}⚠️  extensions/docs/LOCAL_VS_MODAL.md missing${NC}"
fi

if [ -f "extensions/experiments/debug/README.md" ]; then
    echo -e "${GREEN}✓ extensions/experiments/debug/README.md exists${NC}"
else
    echo -e "${YELLOW}⚠️  extensions/experiments/debug/README.md missing${NC}"
fi

echo ""

# 7. Test dry-run execution
echo "7. Testing dry-run execution..."

# Check if dataset cache exists and has files
if [ -d "extensions/local/datasets_cache" ] && [ "$(ls -A extensions/local/datasets_cache 2>/dev/null)" ]; then
    if python extensions/tools/run_eval.py --env local --eval-mode retrieval --dry-run > /dev/null 2>&1; then
        echo -e "${GREEN}✓ Local dry-run successful${NC}"
    else
        echo -e "${RED}❌ Local dry-run failed${NC}"
        echo "   Try: python extensions/tools/run_eval.py --env local --eval-mode retrieval --dry-run"
        FAILURES=$((FAILURES + 1))
    fi
else
    echo -e "${YELLOW}⚠️  Dataset cache empty - skipping local dry-run${NC}"
    echo "   One-time setup: ./extensions/local/download/download_wiki_dpr.sh --index_name exact"
fi

# Only test Modal if it's installed
if python -c "import modal" 2>/dev/null; then
    if python extensions/tools/run_eval.py --env modal --eval-mode retrieval --dry-run > /dev/null 2>&1; then
        echo -e "${GREEN}✓ Modal dry-run successful${NC}"
    else
        echo -e "${YELLOW}⚠️  Modal dry-run failed (may need authentication)${NC}"
    fi
else
    echo -e "${YELLOW}⚠️  Modal not installed (skipping Modal dry-run)${NC}"
fi

echo ""

# 8. Check .gitignore
echo "8. Checking .gitignore..."
if grep -q "extensions/experiments/debug" .gitignore; then
    echo -e "${GREEN}✓ .gitignore updated for diagnostic scripts${NC}"
else
    echo -e "${YELLOW}⚠️  .gitignore not updated${NC}"
fi

echo ""

# Final summary
echo "======================================"
if [ $FAILURES -eq 0 ]; then
    echo -e "${GREEN}✅ All critical checks passed!${NC}"
    echo "======================================"
    echo ""
    echo "Next steps:"
    echo "  1. Test locally: python extensions/tools/run_eval.py --env local --eval-mode e2e --dry-run"
    echo "  2. Install deps: pip install -r requirements.txt"
    echo "  3. Run verification: bash extensions/scripts/test_generation_fixes.sh"
    echo ""
    exit 0
else
    echo -e "${RED}❌ $FAILURES checks failed!${NC}"
    echo "======================================"
    echo ""
    echo "Please fix the issues above before proceeding."
    echo ""
    exit 1
fi
