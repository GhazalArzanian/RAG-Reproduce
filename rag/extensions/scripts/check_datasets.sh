#!/usr/bin/env bash
# Check what datasets are available for testing

set -euo pipefail

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo "======================================"
echo "Dataset Availability Check"
echo "======================================"
echo ""

# Check DPR evaluation datasets
echo "DPR Evaluation Datasets:"
DATASETS=("biencoder-nq-dev" "biencoder-trivia-dev" "biencoder-webq-dev" "biencoder-curated-dev")
for dataset in "${DATASETS[@]}"; do
    if [ -f "extensions/local/data/dpr_data/${dataset}.questions" ]; then
        COUNT=$(wc -l < "extensions/local/data/dpr_data/${dataset}.questions")
        echo -e "  ${GREEN}✓${NC} ${dataset} (${COUNT} questions)"
    else
        echo -e "  ${RED}✗${NC} ${dataset} (not found)"
    fi
done

echo ""

# Check test-100 subsets
echo "test-100 Subsets:"
TEST_DATASETS=("test-100-biencoder-nq-dev" "test-100-biencoder-trivia-dev" "test-100-biencoder-webq-dev")
if [ -d "extensions/local/data/dpr_data/test_subset" ]; then
    for dataset in "${TEST_DATASETS[@]}"; do
        if [ -f "extensions/local/data/dpr_data/test_subset/${dataset}.questions" ]; then
            COUNT=$(wc -l < "extensions/local/data/dpr_data/test_subset/${dataset}.questions")
            echo -e "  ${GREEN}✓${NC} ${dataset} (${COUNT} questions)"
        else
            echo -e "  ${RED}✗${NC} ${dataset} (not found)"
        fi
    done
else
    echo -e "  ${YELLOW}⚠️  test_subset directory not found${NC}"
    echo "  Run: ./extensions/scripts/create_test_subset.sh"
fi

echo ""

# Check wiki_dpr dataset
echo "wiki_dpr Dataset (for FAISS index):"
if [ -d "extensions/local/datasets_cache" ] && [ "$(ls -A extensions/local/datasets_cache 2>/dev/null)" ]; then
    # Count arrow files
    ARROW_COUNT=$(find extensions/local/datasets_cache -name "*.arrow" 2>/dev/null | wc -l)
    if [ "$ARROW_COUNT" -gt 0 ]; then
        echo -e "  ${GREEN}✓${NC} wiki_dpr dataset found (${ARROW_COUNT} Arrow files)"
    else
        echo -e "  ${YELLOW}⚠️${NC} datasets_cache exists but no Arrow files found"
    fi
else
    echo -e "  ${RED}✗${NC} wiki_dpr dataset not found"
    echo "  Options:"
    echo "    - Dummy: python extensions/local/download/download_wiki_dpr.py --use_dummy_dataset"
    echo "    - Full: ./extensions/local/download/download_wiki_dpr.sh --index_name exact"
fi

echo ""
echo "======================================"
echo ""
echo "To set up everything automatically:"
echo "  ./extensions/scripts/setup_local_testing.sh"
echo ""
