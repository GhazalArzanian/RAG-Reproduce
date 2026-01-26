#!/bin/bash
# K-Value Ablation Study
# Tests optimal retrieval depth for RAG-Token on Natural Questions

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
EXT_DIR="${ROOT_DIR}/extensions"
cd "${ROOT_DIR}"

echo "=========================================="
echo "K-VALUE ABLATION STUDY"
echo "=========================================="
echo ""
echo "Testing k ∈ {1, 3, 5, 10, 20} on RAG-Token-NQ"
echo "Expected runtime: ~35 minutes (parallel execution)"
echo "Expected cost: ~\$3.50"
echo ""

# Create results directory
mkdir -p "${EXT_DIR}/results/k_ablation"

# Track PIDs for parallel execution
PIDS=()

# Run all k-values in parallel
for k in 1 3 5 10 20; do
    echo "Launching k=$k evaluation..."
    modal run extensions/modal/modal_rag_eval.py::run_e2e \
        --model facebook/rag-token-nq \
        --dataset biencoder-nq-dev \
        --n-docs $k &

    PIDS+=($!)
    sleep 2  # Stagger starts slightly
done

echo ""
echo "All 5 evaluations launched in parallel!"
echo "PIDs: ${PIDS[@]}"
echo ""
echo "Waiting for completion..."

# Wait for all background jobs
for pid in "${PIDS[@]}"; do
    wait $pid
    echo "  ✓ Process $pid completed"
done

echo ""
echo "=========================================="
echo "K-VALUE ABLATION COMPLETE"
echo "=========================================="
echo ""
echo "Results saved to Modal volume: evaluation-results"
echo ""
echo "Next steps:"
echo "  1. Download results: modal volume get evaluation-results /results/ ./extensions/results/k_ablation/"
echo "  2. Parse results: python extensions/tools/parse_k_ablation.py"
echo "  3. Generate plots: python extensions/tools/plot_k_ablation.py"
echo ""
