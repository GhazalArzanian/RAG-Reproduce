#!/usr/bin/env bash
# Create test-100 subsets from full DPR evaluation datasets
# This enables rapid local iteration without needing the full 8K+ questions

set -euo pipefail

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

SUBSET_DIR="extensions/local/data/dpr_data/test_subset"
NUM_QUESTIONS=100

echo "======================================"
echo "Creating test-100 Subsets"
echo "======================================"

# Create subset directory
mkdir -p "$SUBSET_DIR"

# Datasets to create subsets for
DATASETS=("biencoder-nq-dev" "biencoder-trivia-dev" "biencoder-webq-dev")

for dataset in "${DATASETS[@]}"; do
    echo -e "\n${YELLOW}Processing $dataset...${NC}"

    # Check if source files exist
    if [ ! -f "extensions/local/data/dpr_data/${dataset}.questions" ]; then
        echo -e "${YELLOW}⚠️  Warning: ${dataset}.questions not found, skipping${NC}"
        continue
    fi

    # Create subset files
    echo "  Creating test-100-${dataset}.questions (${NUM_QUESTIONS} questions)"
    head -n ${NUM_QUESTIONS} "extensions/local/data/dpr_data/${dataset}.questions" > "$SUBSET_DIR/test-100-${dataset}.questions"

    echo "  Creating test-100-${dataset}.pages (gold retrieval answers)"
    head -n ${NUM_QUESTIONS} "extensions/local/data/dpr_data/${dataset}.pages" > "$SUBSET_DIR/test-100-${dataset}.pages"

    echo "  Creating test-100-${dataset}.answers_qa (gold E2E answers)"
    head -n ${NUM_QUESTIONS} "extensions/local/data/dpr_data/${dataset}.answers_qa" > "$SUBSET_DIR/test-100-${dataset}.answers_qa"

    echo -e "${GREEN}✓ test-100-${dataset} created${NC}"
done

echo ""
echo "======================================"
echo "✓ test-100 Subsets Created!"
echo "======================================"
echo ""
echo "Created subsets in: $SUBSET_DIR"
ls -lh "$SUBSET_DIR"

echo ""
echo "Usage:"
echo "  python extensions/tools/run_eval.py --env local --eval-mode retrieval --dataset test-100-biencoder-nq-dev"
echo "  python extensions/tools/run_eval.py --env local --eval-mode e2e --dataset test-100-biencoder-nq-dev"
