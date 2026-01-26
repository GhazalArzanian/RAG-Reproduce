# RAG Evaluation Workflow Guide

**Complete step-by-step guide for running RAG evaluations: Local testing → Validation → Modal execution**

This guide walks you through the complete evaluation workflow, from initial setup through local testing to final Modal execution.

---

## Table of Contents

1. [Overview](#overview)
2. [Prerequisites](#prerequisites)
3. [One-Time Setup](#one-time-setup)
4. [Local Testing Workflow](#local-testing-workflow)
5. [Validation](#validation)
6. [Modal Execution](#modal-execution)
7. [Results Analysis](#results-analysis)
8. [Troubleshooting](#troubleshooting)

---

## Overview

### Why This Workflow?

**Problem:** Running evaluations directly on Modal is expensive ($1.50 per run). Testing broken code wastes credits.

**Solution:** Test locally first with subset dataset (1.3M passages), validate results, then run on Modal with full dataset (21M passages).

### Workflow Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                     Evaluation Workflow                     │
└─────────────────────────────────────────────────────────────┘

1. One-Time Setup
   ├─ Install dependencies
   ├─ Download local subset dataset
   └─ Setup Modal (if using)
         ↓

2. Local Testing (Free, 15-20 min)
   ├─ Run evaluation on 1.3M subset
   ├─ Check EM > 30%
   ├─ Verify answers > 1 token
   └─ Validate answer quality
         ↓

3. Validation
   ├─ Run verification scripts
   ├─ Compare with expected thresholds
   └─ Review sample predictions
         ↓

4. Modal Execution (~$1.50, 25-35 min)
   ├─ Run on full 21M dataset
   ├─ Expected EM > 44%
   └─ Download results
         ↓

5. Results Analysis
   ├─ Compare local vs Modal
   ├─ Interpret differences
   └─ Document findings
```

---

## Prerequisites

### System Requirements

**Local Testing:**
- **Python:** 3.11 (required for datasets<4.0)
- **RAM:** 16GB minimum, 24GB recommended
- **Disk:** 10-15GB for subset dataset + cache
- **GPU:** Optional (CUDA compatible), CPU works fine

**Modal Testing:**
- **Modal account:** Free tier available at modal.com
- **Internet:** Stable connection for cloud execution

### Required Knowledge

- Basic command line usage (cd, ls, python)
- Understanding of git (optional, for version control)
- Basic Python (for understanding scripts)

---

## One-Time Setup

This section needs to be completed once. After setup, skip to [Local Testing Workflow](#local-testing-workflow).

### Step 1: Clone Repository

```bash
# Clone the repository
git clone <repository-url>
cd RAG-Reproduce/rag/

# Verify you're in the correct directory
ls -la
# Should see: eval_rag.py, extensions/tools/run_eval.py, extensions/config/, extensions/docs/, etc.
```

### Step 2: Create Python Environment

```bash
# Run automated setup script
./extensions/local/setup/setup_env.sh

# This script:
# - Creates venv with Python 3.11
# - Installs all dependencies from requirements.txt
# - Validates datasets==3.6.0
# - Takes ~5-10 minutes

# Activate the environment
source ./extensions/local/venv/bin/activate

# Verify installation
python --version  # Should show: Python 3.11.x
pip show datasets  # Should show: Version: 3.6.0
```

**Manual alternative (if script fails):**
```bash
# Create virtual environment
python3.11 -m venv ./extensions/local/venv
source ./extensions/local/venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Verify
python --version
pip show datasets
```

### Step 3: Set Environment Variables

```bash
# Load environment variables (every new terminal session)
source ./extensions/local/config/env.sh

# This sets:
# - HF_HOME=./extensions/local/hf_cache
# - HF_DATASETS_CACHE=./extensions/local/datasets_cache
# - OpenMP/MPS settings (prevents crashes on macOS)

# Verify
echo $HF_DATASETS_CACHE
# Should show: /path/to/rag/extensions/local/datasets_cache
```

**Pro tip:** Add to your shell profile (~/.bashrc or ~/.zshrc):
```bash
# Add this line
alias rag-env='cd /path/to/rag && source ./extensions/local/venv/bin/activate && source ./extensions/local/config/env.sh'

# Then just run: rag-env
```

### Step 4: Download Local Subset Dataset

```bash
# Download wiki_dpr subset (10/161 files = 1.3M passages)
./extensions/local/download/download_wiki_dpr.sh --index_name exact

# Progress:
# [1/10] Downloading psgs_w100.00.tsv.gz... ✓
# [2/10] Downloading psgs_w100.01.tsv.gz... ✓
# ...
# [10/10] Downloading psgs_w100.09.tsv.gz... ✓
#
# Converting to Arrow format...
# Saved to: ./extensions/local/datasets_cache/
#
# Time: ~10-15 minutes
# Size: ~6GB

# Verify download
ls -lh ./extensions/local/datasets_cache/
# Should see multiple .arrow files
```

### Step 5: Download Evaluation Data

```bash
# Download DPR evaluation questions and gold answers
./extensions/local/download/download_dpr_eval.sh --name biencoder-nq-dev

# Downloads:
# - biencoder-nq-dev.json (questions and gold passages)
# - Saves to: ./extensions/local/data/dpr_data/
#
# Time: ~1-2 minutes

# Prepare evaluation data (format conversion)
./extensions/local/data/prepare_dpr_eval.sh --name biencoder-nq-dev

# Creates:
# - biencoder-nq-dev.questions (one question per line)
# - biencoder-nq-dev.pages (gold retrieval answers)
# - biencoder-nq-dev.answers_qa (gold generation answers)
#
# Time: ~1 minute

# Verify
ls ./extensions/local/data/dpr_data/biencoder-nq-dev.*
# Should see: .questions, .pages, .answers_qa
```

### Step 6: Setup Modal (Optional, for Cloud Execution)

**Only needed if you plan to run Modal evaluations.**

```bash
# Install Modal
pip install modal

# Authenticate (opens browser)
modal token new
# Follow instructions in browser
# Free tier available: 30 free compute credits/month

# Verify authentication
modal token current
# Should show your email

# Run one-time Modal setup (builds full dataset cache)
modal run extensions/modal/modal_rag_eval.py::setup_all

# This runs 4 setup steps:
# Step 1/4: Download wiki_dpr full (161 files, ~70GB)
#   → Saves to Modal volume: wiki-dpr-dataset
#   → Time: ~30-40 min
#
# Step 2/4: Build FAISS index (21M vectors)
#   → Saves to Modal volume: faiss-index-cache
#   → Time: ~40-60 min
#
# Step 3/4: Cache concatenated dataset
#   → Optimizes future loads (12-18 min → 1-2 sec)
#   → Time: ~15-20 min
#
# Step 4/4: Download DPR eval data
#   → Saves to Modal volume: evaluation-results
#   → Time: ~2-5 min
#
# Total time: ~90-120 minutes
# Total cost: ~$5 (one-time)

# Verify Modal volumes
modal volume ls
# Should see:
# - wiki-dpr-dataset
# - faiss-index-cache
# - hf-model-cache
# - evaluation-results
```

### Step 7: Verify Setup

```bash
# Run automated verification
./extensions/scripts/verify_phase_a.sh

# Checks:
# ✓ Python 3.11 installed
# ✓ datasets==3.6.0 installed
# ✓ PyYAML installed
# ✓ Config files exist (local.yaml, modal.yaml)
# ✓ extensions/tools/run_eval.py exists and executable
# ✓ Generation fixes applied
# ✓ Requirements files updated
# ✓ Documentation exists
# ✓ Dry-run execution works
# ✓ .gitignore updated
#
# If all checks pass: ✅ Setup complete!
```

**Setup complete! You only need to do this once.**

---

## Local Testing Workflow

Use this workflow whenever you want to test changes or iterate quickly.

### Step 1: Activate Environment

```bash
# Navigate to repository
cd /path/to/RAG-Reproduce/rag/

# Activate environment
source ./extensions/local/venv/bin/activate
source ./extensions/local/config/env.sh

# Verify
which python
# Should show: /path/to/rag/extensions/local/venv/bin/python
```

### Step 2: Choose Evaluation Mode

**Retrieval-Only (Faster, ~5-10 min):**
- Tests document retrieval quality
- Measures Precision@k (P@1, P@5, P@10)
- Useful for testing retrieval configuration
- Expected: P@1 > 40%

**End-to-End (Slower, ~15-20 min):**
- Tests retrieval + generation pipeline
- Measures Exact Match (EM) and F1 scores
- Tests complete RAG functionality
- Expected: EM > 30%

**Choose based on what you're testing:**
- Testing retrieval changes? → Use retrieval mode
- Testing generation changes? → Use e2e mode
- Testing complete pipeline? → Use e2e mode

### Step 3: Run Dry Run (Recommended)

```bash
# Check what command would execute (no actual run)
python extensions/tools/run_eval.py --env local --eval-mode e2e --dry-run

# Output shows:
# ======================================================================
#   RAG Evaluation - LOCAL Environment
# ======================================================================
#   Mode:          e2e
#   Model:         facebook/rag-sequence-nq
#   Dataset:       biencoder-nq-dev
#   Cost/Time:     Free (~15-20 min)
#   Expected EM:   >30%
# ======================================================================
#
# 🔍 DRY RUN - Would execute:
#    python extensions/tools/eval_rag_subset.py --eval_mode e2e --eval_batch_size 4 ...

# Review the command, verify parameters look correct
```

### Step 4: Run Local Evaluation

```bash
# Run actual evaluation
python extensions/tools/run_eval.py --env local --eval-mode e2e

# Output (example):
# Loading configuration for local environment...
#
# Validating local environment setup...
# ✓ Dataset cache found: ./extensions/local/datasets_cache
#
# ======================================================================
#   RAG Evaluation - LOCAL Environment
# ======================================================================
#   Mode:          e2e
#   Model:         facebook/rag-sequence-nq
#   Dataset:       biencoder-nq-dev
#   Cost/Time:     Free (~15-20 min)
#   Expected EM:   >30%
# ======================================================================
#
# ▶️  Starting e2e evaluation...
#
# Loading wiki_dpr dataset (subset)...
# Loaded 1,300,000 passages (10/161 files)
#
# Loading FAISS index...
# ✓ FAISS index loaded (1.3M vectors)
#
# Loading model facebook/rag-sequence-nq...
# ✓ Model loaded (FP32 precision)
#
# Evaluating 3610 questions (batch_size=4)...
# [1/903] Processing batch 1/903...
# [10/903] Processing batch 10/903...
# ...
# [903/903] Processing batch 903/903... Done!
#
# Computing metrics...
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Results (Local Subset, 1.3M passages):
#   Exact Match (EM): 32.1%
#   F1 Score: 36.8%
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# Predictions saved to: predictions_e2e_local.txt
#
# ✅ Evaluation completed successfully!
#
# Time: ~17 minutes
```

### Step 5: Review Predictions

```bash
# Look at first few predictions
head -20 predictions_e2e_local.txt

# Example output:
# Question: What is the capital of France?
# Predicted: Paris
# Gold: ['Paris']
# EM: 1.0, F1: 1.0
#
# Question: Who wrote Romeo and Juliet?
# Predicted: William Shakespeare
# Gold: ['William Shakespeare', 'Shakespeare']
# EM: 1.0, F1: 1.0
#
# Question: When did World War II end?
# Predicted: in 1945
# Gold: ['1945', 'September 2, 1945']
# EM: 0.0, F1: 0.67
# ...

# Check for issues:
# ✓ Answers are multi-token (not just 1 token)
# ✓ Answers are coherent and relevant
# ✓ Answers match or partially match gold answers
```

### Step 6: Quick Quality Check

```bash
# Test generation parameter fixes
./extensions/scripts/test_generation_fixes.sh

# Checks:
# ✓ bad_words_ids removed from eval_rag.py
# ✓ min_length default is 5
# ✓ seed parameter exists
# ✓ use_fp16 parameter exists
#
# Runs small test with dummy questions:
# Question: What is the capital of France?
# Generated: Paris (✓ multi-token answer)
#
# ✅ Generation parameter checks passed!
```

---

## Validation

Before running expensive Modal evaluation, validate local results.

### Validation Checklist

```bash
# 1. EM Score Check
#    Local EM should be > 30%
#    If < 20%: Something is wrong, debug before Modal

# 2. Answer Length Check
#    Answers should be > 1 token
#    Count 1-token answers:
grep -c "^. $" predictions_e2e_local.txt
# Should be very low (< 5%)

# 3. Answer Quality Check
#    Manually review ~10 random predictions
head -50 predictions_e2e_local.txt
# Check: Are answers coherent? Relevant? Match gold?

# 4. Parameter Check
#    Verify generation fixes applied
grep "bad_words_ids" eval_rag.py
# Should NOT find it (or only in comments)

grep "min_length.*5" eval_rag.py
# Should find: default=5

# 5. Run full verification
./extensions/scripts/verify_phase_a.sh
# All checks should pass
```

### Expected Local Results

| Metric | Expected Range | What It Means |
|--------|---------------|---------------|
| **EM** | 30-35% | Good! Subset corpus is smaller |
| **F1** | 35-40% | Partial matches counted |
| **P@1** | 40-45% | Top doc contains answer |
| **P@10** | 80-85% | Answer in top-10 docs |

**If results are outside these ranges:**

| Problem | Possible Cause | Solution |
|---------|---------------|----------|
| EM < 20% | Generation bug not fixed | Check bad_words_ids removed, min_length=5 |
| EM > 45% | Incorrect gold data | Verify using .answers_qa file |
| Answers 1 token | old bad_words_ids bug | Run ./extensions/scripts/test_generation_fixes.sh |
| OOM errors | Batch size too high | Reduce batch_size in extensions/config/local.yaml |

### Manual Validation

```bash
# Pick a random question and trace through pipeline
python -c "
import random
with open('extensions/local/data/dpr_data/biencoder-nq-dev.questions') as f:
    questions = f.readlines()
q = random.choice(questions).strip()
print(f'Random question: {q}')
"

# Run evaluation with debug logging on this question
# (requires code modification to enable debug_log=True)

# Expected output:
# Question: What year was the film The Matrix released?
# Retrieved documents:
#   [1] The Matrix - Wikipedia
#       The Matrix is a 1999 science fiction action film...
#   [2] The Matrix Reloaded - Wikipedia
#       ...
# Generated answer: 1999
# Gold answers: ['1999']
# EM: 1.0 ✓
```

---

## Modal Execution

Once local validation passes, run on Modal for final results.

### Pre-Flight Check

```bash
# 1. Verify Modal setup complete
modal volume ls
# Should see 4 volumes

# 2. Check Modal authentication
modal token current
# Should show your email

# 3. Dry run Modal execution
python extensions/tools/run_eval.py --env modal --eval-mode e2e --dry-run

# Expected output:
# ======================================================================
#   RAG Evaluation - MODAL Environment
# ======================================================================
#   Mode:          e2e
#   Model:         facebook/rag-sequence-nq
#   Dataset:       biencoder-nq-dev
#   Cost/Time:     ~$1.50 (~25-35 min)
# ======================================================================
#
# 🔍 DRY RUN - Would execute:
#    modal run extensions/modal/modal_rag_eval.py::run_e2e --model ... --dataset ...
```

### Run Modal Evaluation

```bash
# Run full evaluation on Modal
python extensions/tools/run_eval.py --env modal --eval-mode e2e

# Output (example):
# Loading configuration for modal environment...
#
# Validating modal environment setup...
# ✓ Modal installed
# ✓ Modal authenticated
#
# ======================================================================
#   RAG Evaluation - MODAL Environment
# ======================================================================
#   Mode:          e2e
#   Model:         facebook/rag-sequence-nq
#   Dataset:       biencoder-nq-dev
#   Cost/Time:     ~$1.50 (~25-35 min)
# ======================================================================
#
# ▶️  Starting e2e evaluation...
#
# Submitting to Modal...
# ✓ Job submitted: task-abc123
#
# [Modal logs follow...]
# ✓ Mounted volumes:
#   - wiki-dpr-dataset (70GB)
#   - faiss-index-cache (6GB)
#   - hf-model-cache (10GB)
#   - evaluation-results
#
# ⚡ Loading cached dataset (21,015,324 passages)...
# ✓ Loaded in 1.8 seconds (cached!)
#
# ✓ Loading FAISS index...
# ✓ Index validated: 21,015,324 vectors
#
# ✓ Loading model facebook/rag-sequence-nq (FP16)...
# ✓ Model loaded on L40S GPU
#
# Evaluating 3610 questions (batch_size=8, FP16)...
# [1/452] Processing batch 1/452...
# [10/452] Processing batch 10/452...
# ...
#
# E2E GENERATION DEBUG - First Question:
# Question: What is the capital of France?
# Retrieved 5 documents:
#   [1] Paris - Wikipedia
#       Paris is the capital and most populous city of France...
#   [2] France - Wikipedia
#       ...capital Paris...
# Generated Answer: Paris
# Generation params: num_beams=4, min_len=5, max_len=50
#
# ...
# [452/452] Processing batch 452/452... Done!
#
# Computing metrics...
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Results (Modal Full, 21M passages):
#   Exact Match (EM): 44.2%
#   F1 Score: 51.3%
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# Results saved to:
# /results/20260123_143022_rag-sequence-nq_biencoder-nq-dev_e2e/
#   - predictions.txt
#   - metrics.json
#   - summary.txt
#
# ✅ Evaluation completed successfully!
#
# Time: 28 minutes
# Cost: ~$1.45
```

### Download Results

```bash
# List available results
modal volume ls evaluation-results

# Output:
# evaluation-extensions/results/results/
#   20260123_143022_rag-sequence-nq_biencoder-nq-dev_e2e/
#     predictions.txt
#     metrics.json
#     summary.txt

# Download specific results
modal volume get evaluation-results \
    /results/20260123_143022_rag-sequence-nq_biencoder-nq-dev_e2e/ \
    ./results_modal/

# Or download all results
modal volume get evaluation-results /results/ ./extensions/results/

# Verify download
ls -lh ./results_modal/
# Should see: predictions.txt, metrics.json, summary.txt
```

---

## Results Analysis

### Compare Local vs Modal

```bash
# Use comparison script
python extensions/scripts/compare_results.py \
    --local predictions_e2e_local.txt \
    --modal results_modal/predictions.txt

# Output (example):
# ============================================================
# Results Comparison: Local Subset vs Modal Full
# ============================================================
#
# EXACT MATCH (EM):
#   Local subset:  32.1%
#   Modal full:    44.2%
#   Difference:    +12.1% (+37.7%)
#   Explanation: Subset has 1.3M passages (6.2% of full 21M)
#                Lower EM expected due to smaller corpus
#
# F1 SCORE:
#   Local subset:  36.8%
#   Modal full:    51.3%
#   Difference:    +14.5% (+39.4%)
#   Explanation: Generation should be similar
#                Large difference suggests retrieval impact
#
# PRECISION@1:
#   Local subset:  42.3%
#   Modal full:    52.7%
#   Difference:    +10.4% (+24.6%)
#   Explanation: Subset has 1.3M passages (6.2% of full 21M)
#                Lower P@k expected due to smaller corpus
# ============================================================
#
# ✅ Analysis: Results are as expected!
#    - Local scores within expected range (30-35% EM)
#    - Modal scores match paper targets (44% EM)
#    - Difference (~12 points) explained by corpus size
```

### Interpret Results

| Scenario | Local EM | Modal EM | Interpretation |
|----------|----------|----------|----------------|
| **Ideal** | 30-35% | 43-45% | ✅ Everything working correctly |
| **Good** | 28-32% | 42-46% | ✅ Within acceptable variance |
| **Investigate** | <28% | 43-45% | ⚠️ Local issue (dataset? parameters?) |
| **Investigate** | 30-35% | <42% | ⚠️ Modal issue (cache? index?) |
| **Problem** | <25% | <40% | ❌ Likely generation bug not fixed |

**Gap Analysis:**

Expected gap: **10-15 points EM** (local lower than Modal)

**Why?**
- Local uses 6.2% of full corpus (1.3M vs 21M passages)
- Fewer passages = lower chance of containing answer
- Retrieval P@1: 42% (local) vs 53% (Modal) = 11 point gap
- This gap propagates to generation: If retrieval fails, generation can't produce correct answer

**If gap is < 5 points or > 20 points:**
- Check dataset loaded correctly (passage count)
- Verify FAISS index matches dataset
- Compare retrieved documents manually

### Extract Insights

```bash
# Find questions where local succeeded but Modal failed
comm -13 \
    <(grep "EM: 1.0" predictions_e2e_local.txt | cut -d: -f1 | sort) \
    <(grep "EM: 1.0" results_modal/predictions.txt | cut -d: -f1 | sort)

# Find questions where both failed
comm -12 \
    <(grep "EM: 0.0" predictions_e2e_local.txt | cut -d: -f1 | sort) \
    <(grep "EM: 0.0" results_modal/predictions.txt | cut -d: -f1 | sort)

# Analyze failure patterns
grep "EM: 0.0" predictions_e2e_local.txt | head -20
# Look for:
# - Wrong answer type (date vs text)
# - Partial matches (low F1 but EM=0)
# - Complete misses (irrelevant answers)
```

### Document Findings

Create a simple results summary:

```bash
# results_summary.md
cat << 'EOF' > results_summary.md
# Evaluation Results Summary

**Date:** $(date +%Y-%m-%d)
**Model:** facebook/rag-sequence-nq
**Dataset:** biencoder-nq-dev (3610 questions)

## Metrics

| Environment | EM | F1 | P@1 | Time | Cost |
|-------------|----|----|-----|------|------|
| Local (1.3M) | 32.1% | 36.8% | 42.3% | 17 min | Free |
| Modal (21M) | 44.2% | 51.3% | 52.7% | 28 min | $1.45 |

## Analysis

- ✅ Local results within expected range (30-35% EM)
- ✅ Modal results match paper targets (44% EM)
- ✅ Gap of 12.1 points explained by corpus size difference

## Sample Predictions

**Correct (EM=1.0):**
- Q: What is the capital of France?
- A: Paris (✓)

**Partial (EM=0.0, F1=0.67):**
- Q: When did World War II end?
- A: in 1945 (Gold: 1945)

**Incorrect (EM=0.0, F1=0.0):**
- Q: [Complex question]
- A: [Irrelevant answer]

## Conclusion

Phase A fixes successfully applied. Generation bug resolved (bad_words_ids removed, min_length=5). Both local and Modal evaluations performing as expected.
EOF
```

---

## Troubleshooting

### Common Issues

#### Issue 1: Low Local EM (<20%)

**Symptoms:**
- Local evaluation shows EM < 20%
- Answers are 1 token or trivial

**Diagnosis:**
```bash
# Check generation fixes applied
./extensions/scripts/test_generation_fixes.sh

# Check for bad_words_ids
grep "bad_words_ids" eval_rag.py
# Should NOT find it (except in comments)

# Check min_length
grep "min_length.*default" eval_rag.py
# Should show: default=5
```

**Solutions:**
1. Re-apply Phase A fixes (see extensions/docs/phase_a/PHASE_A_COMPLETE.md)
2. Verify requirements.txt has datasets==3.6.0
3. Check gold data format (.answers_qa file)

#### Issue 2: Modal Authentication Failed

**Symptoms:**
- Error: "Not authenticated"
- `modal token current` fails

**Solutions:**
```bash
# Re-authenticate
modal token new
# Follow browser instructions

# Verify
modal token current
# Should show your email
```

#### Issue 3: Dataset Cache Not Found

**Symptoms:**
- Error: "Dataset cache not found"
- Evaluation fails to load wiki_dpr

**Solutions:**

**Local:**
```bash
# Re-download subset
./extensions/local/download/download_wiki_dpr.sh --index_name exact

# Verify cache
ls ./extensions/local/datasets_cache/
# Should see .arrow files
```

**Modal:**
```bash
# Re-run setup
modal run extensions/modal/modal_rag_eval.py::setup_all

# Verify volumes
modal volume ls
# Should see wiki-dpr-dataset
```

#### Issue 4: Out of Memory (OOM)

**Symptoms:**
- Process killed during evaluation
- Error: "CUDA out of memory" or "Killed"

**Solutions:**

**Local:**
```bash
# Reduce batch size in extensions/config/local.yaml
evaluation:
  e2e:
    batch_size: 2  # Reduced from 4

# Or use CPU instead of GPU
# (slower but more memory)
```

**Modal:**
```bash
# Already optimized, but can reduce if needed
# Edit extensions/modal/modal_rag_eval.py:run_e2e()
# Change batch_size default from 8 to 4
```

#### Issue 5: Answers Still 1 Token

**Symptoms:**
- Answers are consistently 1 token
- Even after applying fixes

**Diagnosis:**
```bash
# Check actual generation call
grep -A 10 "rag_model.generate" eval_rag.py

# Look for:
# ✓ NO bad_words_ids parameter
# ✓ min_length=args.min_length
# ✓ args.min_length default=5
```

**Solutions:**
1. Check you're running the correct script (not old version)
2. Verify eval_rag.py was actually modified (check git status)
3. Try explicitly passing --min_length 10 to see if issue persists

#### Issue 6: Large EM Gap (>20 points)

**Symptoms:**
- Local EM: 32%, Modal EM: 55% (gap of 23 points)
- Gap larger than expected 10-15 points

**Diagnosis:**
```bash
# Check dataset sizes
# Local should be ~1.3M, Modal ~21M

# If Local shows 21M passages:
# You're loading full dataset locally (incorrect)

# If Modal shows 1.3M passages:
# Modal setup didn't complete correctly
```

**Solutions:**
- Verify config files have correct wiki_dpr_num_files
- Re-run setup scripts to ensure correct dataset loaded

### Getting Help

If issues persist:

1. **Check logs carefully** - Error messages usually indicate the issue
2. **Run verification:** `./extensions/scripts/verify_phase_a.sh`
3. **Review docs:**
   - `extensions/docs/phase_a/PHASE_A_COMPLETE.md` for fixes
   - `extensions/docs/LOCAL_VS_MODAL.md` for parameter differences
4. **Check git status:** Ensure all changes committed
5. **Compare with baseline:** If available, compare parameters

---

## Quick Reference

### Common Commands

```bash
# Setup (one-time)
./extensions/local/setup/setup_env.sh
source ./extensions/local/venv/bin/activate
source ./extensions/local/config/env.sh
./extensions/local/download/download_wiki_dpr.sh --index_name exact
./extensions/local/download/download_dpr_eval.sh --name biencoder-nq-dev
./extensions/local/data/prepare_dpr_eval.sh --name biencoder-nq-dev

# Verification
./extensions/scripts/verify_phase_a.sh

# Local evaluation
python extensions/tools/run_eval.py --env local --eval-mode e2e

# Modal evaluation
python extensions/tools/run_eval.py --env modal --eval-mode e2e

# Compare results
python extensions/scripts/compare_results.py --local local.txt --modal modal.txt

# Download Modal results
modal volume get evaluation-results /results/ ./extensions/results/
```

### Decision Tree

```
Do you have results to reproduce?
├─ No → Start with local testing
│      └─> python extensions/tools/run_eval.py --env local --eval-mode e2e
│
└─ Yes → Have you tested locally?
   ├─ No → Test locally first (saves Modal credits)
   │      └─> python extensions/tools/run_eval.py --env local --eval-mode e2e
   │
   └─ Yes → Did local pass validation?
      ├─ No → Debug locally, check EM > 30%
      │      └─> Review "Validation" section
      │
      └─ Yes → Run on Modal
             └─> python extensions/tools/run_eval.py --env modal --eval-mode e2e
```

---

## Summary

### Key Takeaways

1. **Always test locally first** - Free, fast validation before Modal
2. **Validate results** - EM > 30% locally, >44% Modal
3. **Check answer quality** - Ensure > 1 token, coherent, relevant
4. **Understand the gap** - 10-15 points lower locally is expected
5. **Modal is cached** - Setup once ($5), then fast evaluations ($1.50)

### Success Criteria

| Checkpoint | Criteria | Status |
|------------|----------|--------|
| Setup | All verification checks pass | ☐ |
| Local eval | EM > 30%, answers > 1 token | ☐ |
| Validation | Quality checks pass | ☐ |
| Modal eval | EM > 44%, matches paper | ☐ |
| Comparison | Gap ~10-15 points, explained | ☐ |

### Next Steps

After completing this workflow:

1. **Document results** - Create summary of findings
2. **Experiment** - Try different models, datasets, parameters
3. **Fine-tune** - Use finetune_rag.py for custom models
4. **Iterate** - Repeat workflow for new changes

---

**Questions or issues? Review:**
- Architecture: `ARCHITECTURE.md`
- Parameter differences: `extensions/docs/LOCAL_VS_MODAL.md`
- Phase A fixes: `extensions/docs/phase_a/PHASE_A_COMPLETE.md`
