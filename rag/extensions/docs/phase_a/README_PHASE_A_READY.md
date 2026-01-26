# Phase A: Ready to Execute

**Status:** ✅ **ALL SYSTEMS GO**

All scripts, documentation, and infrastructure are prepared for Phase A execution.

## Quick Start Commands

### Single-Command Execution (Recommended)

```bash
cd /Users/paulhimstedt/Documents/TU_MASTER/deep_learning_for_nlp/RAG-Reproduce/rag

# Execute with pre-flight checks
./extensions/tools/EXECUTE_PHASE_A.sh
```

### Alternative: Manual Execution

```bash
# Run Phase A
./extensions/tools/run_phase_a.sh

# Parse and visualize
python extensions/tools/parse_results.py --markdown
python extensions/tools/plot_results.py
```

### Test Mode (Before Full Run)

```bash
# Test with 100 questions (~$0.10, 2-3 min)
./extensions/tools/EXECUTE_PHASE_A.sh --test
```

## What You'll Get

After execution completes (~2-2.5 hours, ~$12-15):

### Tables
- **table1_summary.txt** - Quick text comparison
- **table1_results.json** - Structured data
- **table1_results.md** - Formatted markdown with deltas

### Plots
- **table1_comparison.png** - Main comparison chart (high-res PNG)
- **table1_comparison.pdf** - Main comparison chart (vector PDF)
- **table1_delta.png** - Delta visualization
- **summary_grid.png** - Comprehensive 2×2 grid

### Raw Results
- 6 metrics files (*_e2e_metrics.txt)
- 6 prediction files (*_e2e_predictions.txt)
- 9 data files (.questions, .pages, .answers_qa)

**Total:** 28 files

## Files Prepared

### ✅ Execution Scripts

| File | Purpose | Status |
|------|---------|--------|
| `extensions/tools/EXECUTE_PHASE_A.sh` | Main entry point with pre-flight checks | ✅ Executable |
| `extensions/tools/run_phase_a.sh` | Phase A orchestration | ✅ Executable |
| `extensions/tools/parse_results.py` | Results parser | ✅ Executable |
| `extensions/tools/plot_results.py` | Visualization generator | ✅ Executable |

### ✅ Phase B Scripts (Future Use)

| File | Purpose | Status |
|------|---------|--------|
| `extensions/tools/prepare_msmarco_subset.py` | MS-MARCO data preparation | ✅ Executable |
| `extensions/modal/modal_lora_finetune.py` | LoRA finetuning on Modal | ✅ Executable |

### ✅ Documentation

| File | Purpose |
|------|---------|
| `README_PHASE_A_READY.md` | This file - quick reference |
| `PREPARATION_CHECKLIST.md` | Pre-execution verification |
| `PHASE_A_README.md` | Complete Phase A guide |
| `START_PHASE_A.md` | Step-by-step execution guide |
| `~/.claude/plans/typed-baking-stallman.md` | Full reproduction plan (updated) |

### ✅ Existing Infrastructure

| Component | Status |
|-----------|--------|
| Modal setup | ✅ Complete |
| Wiki-DPR dataset (70GB) | ✅ On Modal |
| FAISS index (6GB) | ✅ On Modal |
| HF model cache (10GB) | ✅ On Modal |
| Evaluation functions | ✅ In extensions/modal/modal_rag_eval.py |
| Download scripts | ✅ In extensions/local/download/ |
| Data prep scripts | ✅ In extensions/local/data/ |

## Expected Workflow

```
1. Execute Phase A
   └─> ./extensions/tools/EXECUTE_PHASE_A.sh
       ├─> Pre-flight checks (Python, Modal, packages)
       ├─> Download DPR datasets (3 datasets, local)
       ├─> Prepare evaluation files (.questions, .pages, .answers_qa)
       ├─> Upload to Modal volume
       ├─> Run 6 evaluations (3 datasets × 2 models)
       │   ├─> NQ + RAG-Sequence (~15-20 min, ~$1.50)
       │   ├─> NQ + RAG-Token (~15-20 min, ~$1.50)
       │   ├─> TriviaQA + RAG-Sequence (~15-20 min, ~$1.50)
       │   ├─> TriviaQA + RAG-Token (~15-20 min, ~$1.50)
       │   ├─> WebQuestions + RAG-Sequence (~15-20 min, ~$1.50)
       │   └─> WebQuestions + RAG-Token (~15-20 min, ~$1.50)
       ├─> Download results from Modal
       └─> Generate summary table

2. Parse Results
   └─> python extensions/tools/parse_results.py --markdown
       ├─> Extract EM/F1 from metrics files
       ├─> Generate table1_results.json
       └─> Generate table1_results.md

3. Generate Plots
   └─> python extensions/tools/plot_results.py
       ├─> table1_comparison.png/.pdf (main chart)
       ├─> table1_delta.png (delta visualization)
       └─> summary_grid.png (2×2 overview)

4. Review Results
   └─> View tables and plots
       ├─> cat extensions/results/phase_a/table1_results.md
       ├─> open extensions/results/phase_a/table1_comparison.png
       └─> open extensions/results/phase_a/summary_grid.png
```

## Budget & Timeline

| Phase | Duration | Cost |
|-------|----------|------|
| Data preparation | 10 min | $0 |
| Data upload | 1 min | ~$0.10 |
| Evaluations (6 runs) | 1.5-2 hours | ~$9-12 |
| Results parsing | 1 min | $0 |
| Plot generation | 1 min | $0 |
| **Total** | **~2 hours** | **~$9-12** |

## Verification Before Execution

Run these checks before starting:

```bash
# 1. Python version
python --version
# Expected: Python 3.11.x or 3.10.x

# 2. Modal authentication
modal profile current
# Should show your profile

# 3. Modal volumes
modal volume ls
# Should list: wiki-dpr-dataset, faiss-index-cache, hf-model-cache

# 4. Python packages
python -c "import matplotlib, numpy, modal"
# Should run without errors

# 5. Scripts executable
ls -l extensions/tools/EXECUTE_PHASE_A.sh extensions/tools/run_phase_a.sh extensions/tools/parse_results.py extensions/tools/plot_results.py
# All should have 'x' permission

# If all checks pass, you're ready!
./extensions/tools/EXECUTE_PHASE_A.sh
```

## Monitoring Progress

**Terminal 1: Run execution**
```bash
./extensions/tools/EXECUTE_PHASE_A.sh
```

**Terminal 2: Monitor Modal logs**
```bash
modal app logs rag-evaluation --follow
```

**Terminal 3: Check volumes**
```bash
watch -n 30 "modal volume ls evaluation-results"
```

**Download intermediate results:**
```bash
modal volume get evaluation-results /results/ ./extensions/results/phase_a/
```

## Expected Results

### Paper Results (Table 1, Test Sets)

| Dataset | RAG-Token | RAG-Sequence |
|---------|-----------|--------------|
| NQ | 44.1% | 44.5% |
| TriviaQA | 55.2% | 56.8% |
| WebQuestions | 66.1% | 68.0% |
| CuratedTrec | 45.5% | 45.2% |

Note: CuratedTrec is not run by default in `extensions/tools/run_phase_a.sh`; the row is included for paper completeness.

### Our Results (Dev Sets)

Expected delta: **±2-5 percentage points** due to:
- Dev sets vs test sets (test sets not publicly available)
- Different random sampling
- Implementation differences (Hugging Face vs original)

### Quality Indicators

✅ **Good reproduction:**
- Deltas within ±5 percentage points
- Relative ordering preserved (TriviaQA > WebQuestions > NQ)
- RAG-Sequence ≈ RAG-Token (similar performance)

⚠️ **Investigate if:**
- Deltas > ±10 percentage points
- Any EM score < 30% or > 80%
- Relative ordering significantly different

## After Completion

### 1. Verify Success

```bash
# Should output "6"
ls -1 extensions/results/phase_a/*_e2e_metrics.txt | wc -l

# Should show all datasets
cat extensions/results/phase_a/table1_results.md

# Should list 4 plots
ls -1 extensions/results/phase_a/*.png extensions/results/phase_a/*.pdf
```

### 2. Review Results

```bash
# View markdown table
cat extensions/results/phase_a/table1_results.md

# Open plots
open extensions/results/phase_a/table1_comparison.png
open extensions/results/phase_a/summary_grid.png

# Check individual metrics
grep "Exact Match" extensions/results/phase_a/*_metrics.txt
```

### 3. Document Findings

Create summary of:
- Overall delta from paper results
- Any significant deviations
- Possible explanations
- Quality of reproduction

### 4. Archive Results

```bash
# Create timestamped archive
DATE=$(date +%Y%m%d_%H%M%S)
tar -czf "phase_a_results_${DATE}.tar.gz" extensions/results/phase_a/

# Or commit to git
git add extensions/results/phase_a/
git commit -m "Add Phase A reproduction results"
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Modal not authenticated | `modal token new` |
| Missing Modal volumes | `modal run extensions/modal/modal_rag_eval.py::setup_all` |
| matplotlib not installed | `pip install matplotlib numpy` |
| Permission denied | `chmod +x extensions/tools/EXECUTE_PHASE_A.sh extensions/tools/run_phase_a.sh *.py` |
| Out of Modal credits | Check: `modal profile current` |
| Evaluation timeout | Normal for first run (downloads models) |
| Fewer than 6 results | Re-run: `./extensions/tools/run_phase_a.sh --force` |

## Next Steps After Phase A

### Option 1: Document and Finish
- Review and document Phase A results
- Compare with paper
- Write up findings
- **Done!** (Phase A complete)

### Option 2: Continue to Phase B
- LoRA finetuning on MS-MARCO (cost: ~$1-2)
- FEVER classification (cost: ~$1-2)
- Additional ~$3-5 total
- See `extensions/tools/prepare_msmarco_subset.py` and `extensions/modal/modal_lora_finetune.py`

## Support Files

| Need help with... | See file... |
|------------------|-------------|
| Quick execution | `README_PHASE_A_READY.md` (this file) |
| Pre-execution checks | `PREPARATION_CHECKLIST.md` |
| Detailed Phase A guide | `PHASE_A_README.md` |
| Step-by-step commands | `START_PHASE_A.md` |
| Full reproduction plan | `~/.claude/plans/typed-baking-stallman.md` |
| Repository overview | `CLAUDE.md` |

## Summary

**Everything is ready for Phase A execution.**

**Single command to run:**
```bash
./extensions/tools/EXECUTE_PHASE_A.sh
```

**What happens:**
- ✅ Pre-flight checks
- ✅ Data preparation
- ✅ 6 Modal evaluations (~1.5-2 hours, ~$9-12)
- ✅ Results parsing and visualization
- ✅ Table 1 reproduction (NQ/TriviaQA/WebQuestions)

**Outcome:**
- Table 1 comparison (markdown + JSON)
- 4 publication-quality plots (PNG + PDF)
- Full reproduction of RAG paper Table 1

🚀 **Ready when you are!**
