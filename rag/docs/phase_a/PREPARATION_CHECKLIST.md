# Phase A Preparation Checklist

**Status:** ✅ READY TO EXECUTE

All scripts and documentation are prepared. You can now trigger Phase A to obtain Table 1 reproduction results.

## What's Been Prepared

### ✅ Core Scripts Created

1. **`run_phase_a.sh`** - Main orchestration script
   - Downloads and prepares DPR datasets
   - Uploads to Modal
   - Runs all 8 evaluations
   - Downloads results
   - Generates summary
   - Status: ✅ Created, executable

2. **`parse_results.py`** - Results parser
   - Extracts EM/F1 from metrics files
   - Generates JSON and markdown tables
   - Calculates deltas from paper values
   - Status: ✅ Created, executable

3. **`plot_results.py`** - Visualization generator
   - Creates comparison bar charts
   - Generates delta plots
   - Produces summary grid
   - Output: PNG (high-res) + PDF (vector)
   - Status: ✅ Created, executable

4. **`prepare_msmarco_subset.py`** - Phase B data prep
   - Creates minimal MS-MARCO subset (5K samples)
   - Formats for RAG training
   - Status: ✅ Created, executable

5. **`modal_lora_finetune.py`** - Phase B LoRA training
   - Ultra-low-cost finetuning (~$1-2)
   - T4 GPU with LoRA adapters
   - Upload and training functions
   - Status: ✅ Created, executable

### ✅ Documentation Created

1. **`PHASE_A_README.md`**
   - Complete Phase A guide
   - Prerequisites
   - Execution steps
   - Troubleshooting
   - Expected results

2. **`START_PHASE_A.md`**
   - Quick start commands
   - Step-by-step execution
   - Monitoring guide
   - Verification checklist

3. **`PREPARATION_CHECKLIST.md`** (this file)
   - Preparation status
   - Pre-execution verification
   - Execution command reference

4. **Updated plan file** (`~/.claude/plans/typed-baking-stallman.md`)
   - Added comprehensive tables/plots section
   - Generation workflows
   - Expected outputs
   - Customization options

### ✅ Existing Infrastructure

1. **Modal setup** (completed previously)
   - ✅ Wiki-DPR dataset (~70GB)
   - ✅ FAISS index cache (6GB)
   - ✅ HF model cache (~10GB)
   - ✅ Evaluation results volume

2. **Local scripts** (already in repository)
   - ✅ `local/download/download_dpr_eval.sh`
   - ✅ `local/data/prepare_dpr_eval.sh`
   - ✅ `local/data/create_answer_files.sh`
   - ✅ `modal_rag_eval.py` with evaluation functions

## Pre-Execution Verification

### System Requirements

```bash
# 1. Python 3.11 (required for datasets<4.0.0)
python --version
# Expected: Python 3.11.x

# 2. Modal authenticated
modal token new
modal volume ls
# Should show: wiki-dpr-dataset, faiss-index-cache, hf-model-cache

# 3. Required Python packages
pip list | grep -E "(matplotlib|numpy|modal)"
# Should show all three packages
```

### Install Missing Dependencies

```bash
# If matplotlib missing:
pip install matplotlib numpy

# If Modal not set up:
pip install modal
modal token new
modal run modal_rag_eval.py::setup_all  # One-time, ~90-120 min, ~$5
```

### Verify Scripts Are Executable

```bash
cd /Users/paulhimstedt/Documents/TU_MASTER/deep_learning_for_nlp/RAG-Reproduce/rag

# Check permissions
ls -l run_phase_a.sh parse_results.py plot_results.py

# Make executable if needed
chmod +x run_phase_a.sh parse_results.py plot_results.py
```

### Check Modal Credits

```bash
modal profile current
# Verify you have at least $15 in credits for Phase A
```

## Ready to Execute: Phase A

### Single Command Execution (Recommended)

```bash
cd /Users/paulhimstedt/Documents/TU_MASTER/deep_learning_for_nlp/RAG-Reproduce/rag

# This runs everything: data prep, evaluations, results parsing
./run_phase_a.sh
```

**What this does:**
1. Downloads 4 DPR datasets (biencoder-{nq,trivia,webq,curated}-dev)
2. Creates .questions, .pages, .answers_qa files
3. Uploads to Modal volume `dpr-evaluation-data`
4. Runs 8 evaluations on Modal (4 datasets × 2 models)
5. Downloads results to `results/phase_a/`
6. Generates `table1_summary.txt`

**Expected duration:** 2-2.5 hours
**Expected cost:** ~$12-15

### Then Generate Analysis

```bash
# Parse results into JSON and markdown
python parse_results.py --markdown

# Generate all plots
python plot_results.py

# View results
cat results/phase_a/table1_results.md
open results/phase_a/table1_comparison.png
```

## Alternative: Step-by-Step Execution

```bash
# Step 1: Data preparation only (local, ~10 min)
./run_phase_a.sh --prepare

# Step 2: Verify data files
ls -lh local/data/dpr_data/
# Should see 12 files (3 per dataset)

# Step 3: Upload and run evaluations
# (Optionally in separate terminal/tmux session)
./run_phase_a.sh

# Step 4: Download results (if running async)
./run_phase_a.sh --download

# Step 5: Parse and plot
python parse_results.py --markdown
python plot_results.py
```

## Testing with Subset (Cost-Saving)

Before running full evaluations, test with a subset:

```bash
# Test single evaluation with 100 questions (~2-3 min, ~$0.10)
modal run modal_rag_eval.py::run_e2e \
    --model facebook/rag-sequence-nq \
    --dataset biencoder-nq-dev \
    --max-questions 100

# Download test results
modal volume get evaluation-results /results/ ./test_results/

# Verify metrics file format
cat test_results/biencoder-nq-dev_e2e_metrics.txt

# If test looks good, run full Phase A
./run_phase_a.sh
```

## Expected Outputs

After successful Phase A execution, you should have:

### Data Files (local/data/dpr_data/)
- 4 datasets × 3 files = 12 files
- Total size: ~50-100MB

### Result Files (results/phase_a/)
- 8 metrics files (*_e2e_metrics.txt)
- 8 prediction files (*_e2e_predictions.txt)
- 1 summary table (table1_summary.txt)
- 1 JSON results (table1_results.json)
- 1 markdown table (table1_results.md)
- 3 plot images (*.png)
- 1 PDF plot (table1_comparison.pdf)

**Total files:** 35 files

**Total size:** ~500MB-1GB (predictions are large)

## Verification Commands

After execution, run these to verify success:

```bash
cd /Users/paulhimstedt/Documents/TU_MASTER/deep_learning_for_nlp/RAG-Reproduce/rag

# 1. Check data files created (should be 12)
ls -1 local/data/dpr_data/ | wc -l

# 2. Check evaluation results (should be 8)
ls -1 results/phase_a/*_e2e_metrics.txt | wc -l

# 3. Check all metrics parsed (should show 8 results)
grep -c "Parsed:" parse_results.log 2>/dev/null || \
    python parse_results.py --markdown 2>&1 | grep "Parsed:"

# 4. Check plots generated (should be 4)
ls -1 results/phase_a/*.png results/phase_a/*.pdf 2>/dev/null | wc -l

# 5. Verify EM scores are reasonable (40-70%)
grep "Exact Match" results/phase_a/*_e2e_metrics.txt | head -5
```

**All checks pass?** ✅ Phase A complete!

## What Happens Next

### Immediate Next Steps

1. **Review results**
   ```bash
   cat results/phase_a/table1_results.md
   open results/phase_a/summary_grid.png
   ```

2. **Compare with paper Table 1**
   - Check deltas (expected: ±2-5 percentage points)
   - Analyze any significant deviations
   - Document findings

3. **Archive results**
   ```bash
   # Create timestamped backup
   DATE=$(date +%Y%m%d_%H%M%S)
   tar -czf "results_phase_a_${DATE}.tar.gz" results/phase_a/
   ```

### Optional: Proceed to Phase B

If you want to continue with finetuning (cost: ~$3-5):

1. **Download MS-MARCO data**
   ```bash
   mkdir -p data/msmarco
   wget https://msmarco.blob.core.windows.net/msmarco/train_v2.1.json.gz
   wget https://msmarco.blob.core.windows.net/msmarco/dev_v2.1.json.gz
   gunzip data/msmarco/*.json.gz
   ```

2. **Prepare subset**
   ```bash
   python prepare_msmarco_subset.py \
       --train-path data/msmarco/train_v2.1.json \
       --dev-path data/msmarco/dev_v2.1.json \
       --output-dir data/msmarco_subset \
       --train-samples 5000
   ```

3. **Upload and finetune**
   ```bash
   modal run modal_lora_finetune.py::upload_training_data
   modal run modal_lora_finetune.py::finetune_rag_lora
   ```

## Troubleshooting Quick Reference

| Issue | Solution |
|-------|----------|
| Modal not authenticated | `modal token new` |
| Modal volumes missing | `modal run modal_rag_eval.py::setup_all` |
| matplotlib not found | `pip install matplotlib numpy` |
| Permission denied | `chmod +x run_phase_a.sh parse_results.py plot_results.py` |
| No results files | Run evaluations first: `./run_phase_a.sh` |
| Fewer than 8 results | Re-run: `./run_phase_a.sh --force` |
| Out of Modal credits | Add credits or run subset tests |

## Support Resources

- **Phase A README:** `PHASE_A_README.md`
- **Quick Start:** `START_PHASE_A.md`
- **Full Plan:** `~/.claude/plans/typed-baking-stallman.md`
- **Repository Guide:** `CLAUDE.md`
- **Modal Docs:** https://modal.com/docs

## Summary

**Status:** ✅ Everything is prepared and ready to execute

**To start Phase A:**
```bash
cd /Users/paulhimstedt/Documents/TU_MASTER/deep_learning_for_nlp/RAG-Reproduce/rag
./run_phase_a.sh
```

**After completion:**
```bash
python parse_results.py --markdown
python plot_results.py
cat results/phase_a/table1_results.md
```

**Budget:** ~$12-15 for full Phase A
**Time:** ~2-2.5 hours
**Output:** Complete Table 1 reproduction with plots and analysis

🚀 **Ready to execute when you are!**
