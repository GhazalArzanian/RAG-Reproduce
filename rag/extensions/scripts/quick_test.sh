#!/usr/bin/env bash
# Quick smoke test using dummy dataset
# Use this to verify RAG code works without large downloads

set -euo pipefail

echo "======================================"
echo "RAG Quick Smoke Test"
echo "======================================"
echo ""
echo "Running dummy dataset evaluation..."
echo "(This should complete in <2 minutes)"
echo ""

# Run the demo script
./extensions/local/demo/run_rag_demo.sh

echo ""
echo "======================================"
echo "✓ Smoke test passed!"
echo "======================================"
echo ""
echo "Next steps:"
echo "  1. Test with test-100: python extensions/tools/run_eval.py --env local --eval-mode retrieval --dataset test-100-biencoder-nq-dev"
echo "  2. Run full local eval: python extensions/tools/run_eval.py --env local --eval-mode e2e --dataset biencoder-nq-dev"
echo "  3. Validate on Modal: python extensions/tools/run_eval.py --env modal --eval-mode e2e --dataset biencoder-nq-dev"
