#!/usr/bin/env bash
# One-time setup for local testing infrastructure
# This script:
#   1. Verifies DPR evaluation datasets are downloaded
#   2. Creates test-100 subsets for rapid iteration
#   3. Verifies wiki_dpr dataset is available (or downloads dummy dataset)

set -euo pipefail

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo "======================================"
echo "Local Testing Setup"
echo "======================================"
echo ""

# Step 1: Check DPR evaluation datasets
echo "Step 1: Checking DPR evaluation datasets..."
DATASETS=("biencoder-nq-dev" "biencoder-trivia-dev" "biencoder-webq-dev")
MISSING_DATASETS=()

for dataset in "${DATASETS[@]}"; do
    if [ -f "extensions/local/data/dpr_data/${dataset}.questions" ]; then
        echo -e "${GREEN}✓ ${dataset} found${NC}"
    else
        echo -e "${RED}✗ ${dataset} missing${NC}"
        MISSING_DATASETS+=("$dataset")
    fi
done

if [ ${#MISSING_DATASETS[@]} -gt 0 ]; then
    echo -e "\n${YELLOW}Missing datasets detected. Downloading...${NC}"
    for dataset in "${MISSING_DATASETS[@]}"; do
        echo "Downloading ${dataset}..."
        ./extensions/local/download/download_dpr_eval.sh --name "$dataset"
        ./extensions/local/data/prepare_dpr_eval.sh --name "$dataset"
    done
else
    echo -e "\n${GREEN}✓ All DPR datasets available${NC}"
fi

echo ""

# Step 2: Create test-100 subsets
echo "Step 2: Creating test-100 subsets..."
./extensions/scripts/create_test_subset.sh

echo ""

# Step 3: Check wiki_dpr dataset (for FAISS index)
echo "Step 3: Checking wiki_dpr dataset..."

if [ -d "extensions/local/datasets_cache" ] && [ "$(ls -A extensions/local/datasets_cache 2>/dev/null)" ]; then
    echo -e "${GREEN}✓ wiki_dpr dataset found${NC}"
else
    echo -e "${YELLOW}⚠️  wiki_dpr dataset not found${NC}"
    echo ""
    echo "You have two options:"
    echo "  1. Download dummy dataset (few MB, <1 min) - for smoke tests only"
    echo "  2. Download full dataset (~70GB, 1-2 hours) - for full local evaluation"
    echo ""
    read -p "Download dummy dataset now? (y/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Downloading dummy dataset..."
        ./extensions/local/download/download_wiki_dpr.sh --use_dummy_dataset --cache_dir extensions/local/datasets_cache
        echo -e "${GREEN}✓ Dummy dataset downloaded${NC}"
    else
        echo -e "${YELLOW}Skipping dataset download.${NC}"
        echo "You can download later with:"
        echo "  - Dummy: ./extensions/local/download/download_wiki_dpr.sh --use_dummy_dataset --cache_dir extensions/local/datasets_cache"
        echo "  - Full: ./extensions/local/download/download_wiki_dpr.sh --index_name exact"
    fi
fi

echo ""
echo "======================================"
echo "✅ Local Testing Setup Complete!"
echo "======================================"
echo ""
echo "What you can now do:"
echo ""
echo "1. Quick smoke test (1-2 min):"
echo "   ./extensions/scripts/quick_test.sh"
echo ""
echo "2. Test with test-100 subset (10-15 min):"
echo "   python extensions/tools/run_eval.py --env local --eval-mode retrieval --dataset test-100-biencoder-nq-dev"
echo ""
echo "3. Full local evaluation (requires full wiki_dpr download):"
echo "   python extensions/tools/run_eval.py --env local --eval-mode e2e --dataset biencoder-nq-dev"
echo ""
echo "4. Validate on Modal (costs ~\$1.50):"
echo "   python extensions/tools/run_eval.py --env modal --eval-mode e2e --dataset biencoder-nq-dev"
echo ""
