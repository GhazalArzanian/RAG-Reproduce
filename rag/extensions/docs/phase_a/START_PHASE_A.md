# Quick Start: Phase A Execution

This guide shows exactly what to run to execute Phase A and obtain Table 1 reproduction results for NQ/TriviaQA/WebQuestions.

## Prerequisites Check

Before starting, verify:

```bash
# 1. Modal is installed and authenticated
modal token new  # If not already done

# 2. Modal setup is complete (one-time, ~$5, 90-120 min)
modal volume ls wiki-dpr-dataset
modal volume ls faiss-index-cache
modal volume ls hf-model-cache

# If any missing, run:
modal run extensions/modal/modal_rag_eval.py::setup_all
# This downloads the full wiki_dpr corpus + FAISS index into Modal volumes.
```

## Execution Steps

### Step 1: Prepare Local Environment

```bash
cd /Users/paulhimstedt/Documents/TU_MASTER/deep_learning_for_nlp/RAG-Reproduce/rag

# Install plotting dependencies
pip install matplotlib numpy

# Verify scripts are executable
chmod +x extensions/tools/run_phase_a.sh extensions/tools/parse_results.py extensions/tools/plot_results.py
```

### Optional: Local Smoke Test (Free)

```bash
# One-time local data setup (DPR eval + test-100 + dummy wiki_dpr)
./extensions/scripts/setup_local_testing.sh

# Run local smoke evaluation on test-100 datasets
./extensions/tools/run_phase_a.sh --local
```

Notes:
- Uses the test-100 datasets from `extensions/config/local.yaml`.
- Dummy wiki_dpr results are for pipeline validation, not quality.
- Outputs are stored under `extensions/results/phase_a_local/` (per-run predictions + Q/A TSVs, plus retrieval outputs).

### Step 2: Run Phase A

**Option A: Fully automated (recommended)**

```bash
./extensions/tools/run_phase_a.sh
```

This single command will:
1. Download 3 DPR datasets locally
2. Prepare evaluation files (.questions, .pages, .answers_qa)
3. Upload to Modal volume
4. Run all 6 evaluations on Modal (~1.5-2 hours, ~$9-12)
5. Download results
6. Generate summary table

**Option B: Step-by-step (for monitoring)**

```bash
# 1. Prepare data locally (5-10 min)
./extensions/tools/run_phase_a.sh --prepare

# 2. Verify data files created
ls -lh extensions/local/data/dpr_data/

# Expected output:
#   biencoder-nq-dev.questions
#   biencoder-nq-dev.pages
#   biencoder-nq-dev.answers_qa
#   biencoder-trivia-dev.questions
#   ... (9 files total, 3 per dataset)

# 3. Upload to Modal and run evaluations
modal run extensions/modal/modal_rag_eval.py::setup_dpr_data

# 4. Run evaluations one by one (or in parallel terminal sessions)
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model facebook/rag-sequence-nq \
    --dataset biencoder-nq-dev

modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model facebook/rag-token-nq \
    --dataset biencoder-nq-dev

# Repeat for other datasets: biencoder-trivia-dev, biencoder-webq-dev

# 5. Download results
./extensions/tools/run_phase_a.sh --download
```

### Step 3: Parse and Visualize Results

```bash
# Parse metrics into JSON and markdown
python extensions/tools/parse_results.py --markdown

# Expected output:
#   Parsing results from: extensions/results/phase_a
#   Parsed: RAG-Sequence on NQ = 44.2% EM
#   Parsed: RAG-Sequence on TriviaQA = 55.9% EM
#   ...
#   Results saved to: extensions/results/phase_a/table1_results.json
#   Markdown table saved to: extensions/results/phase_a/table1_results.md

# Generate plots
python extensions/tools/plot_results.py

# Expected output:
#   Generating plots from: extensions/results/phase_a/table1_results.json
#   Saved: extensions/results/phase_a/table1_comparison.png
#   Saved: extensions/results/phase_a/table1_comparison.pdf
#   Saved: extensions/results/phase_a/table1_delta.png
#   Saved: extensions/results/phase_a/summary_grid.png
#   All plots generated successfully!
```

### Step 4: Review Results

```bash
# View markdown table
cat extensions/results/phase_a/table1_results.md

# Open plots
open extensions/results/phase_a/table1_comparison.png
open extensions/results/phase_a/summary_grid.png

# Or on Linux:
xdg-open extensions/results/phase_a/table1_comparison.png
```

## Monitoring Progress

**Check Modal logs:**
```bash
modal app logs rag-evaluation
```

**Check evaluation progress:**
```bash
# List completed evaluations
modal volume ls evaluation-results

# Download intermediate results
modal volume get evaluation-results /results/ ./extensions/results/phase_a/
```

**Check local results:**
```bash
# Count completed evaluations
ls -1 extensions/results/phase_a/*_e2e_metrics.txt | wc -l
# Should be 6 when all complete

# Check specific results
grep "Exact Match" extensions/results/phase_a/rag-sequence-nq_biencoder-nq-dev_e2e_metrics.txt
```

## Expected Timeline

| Step | Duration | Cost |
|------|----------|------|
| Data preparation (local) | 5-10 min | $0 |
| Data upload to Modal | 1-2 min | ~$0.10 |
| Evaluation 1-2 (NQ) | 30-40 min | ~$3 |
| Evaluation 3-4 (TriviaQA) | 30-40 min | ~$3 |
| Evaluation 5-6 (WebQuestions) | 30-40 min | ~$3 |
| Results parsing | 1 min | $0 |
| Plot generation | 1 min | $0 |
| **Total** | **1.5-2 hours** | **~$9-12** |

## Verification Checklist

After completion, verify:

- [ ] 3 datasets downloaded to `extensions/local/data/dpr_data/`
- [ ] 9 data files created (3 per dataset: .questions, .pages, .answers_qa)
- [ ] 6 evaluation metrics files in `extensions/results/phase_a/`
- [ ] 6 prediction files in `extensions/results/phase_a/`
- [ ] `table1_results.json` created and populated
- [ ] `table1_results.md` shows all 6 results
- [ ] 4 plot files generated (.png and .pdf)
- [ ] All EM scores within reasonable range (40-70%)

**Quick check:**
```bash
# Should output "6"
ls -1 extensions/results/phase_a/*_e2e_metrics.txt 2>/dev/null | wc -l

# Should show table with values
cat extensions/results/phase_a/table1_results.md

# Should list 4 images
ls -1 extensions/results/phase_a/*.png 2>/dev/null
```

## Troubleshooting

### Modal setup not complete

**Error:** `Volume wiki-dpr-dataset not found`

**Solution:**
```bash
modal run extensions/modal/modal_rag_eval.py::setup_all
# Wait ~90-120 min for setup
```

### Missing dependencies

**Error:** `ModuleNotFoundError: No module named 'matplotlib'`

**Solution:**
```bash
pip install matplotlib numpy
```

### No results files

**Error:** `Results directory not found`

**Solution:**
```bash
# Run evaluations first
./extensions/tools/run_phase_a.sh

# Or download from Modal
modal volume get evaluation-results /results/ ./extensions/results/phase_a/
```

### Partial results (fewer than 6 evaluations)

**Solution:**
```bash
# Check which evaluations completed
ls -1 extensions/results/phase_a/*_e2e_metrics.txt

# Re-run missing evaluations
./extensions/tools/run_phase_a.sh --force

# Or run specific missing evaluation
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model facebook/rag-sequence-nq \
    --dataset biencoder-trivia-dev
```

## Cost Control

**To minimize costs during testing:**

```bash
# Test with subset (100 questions instead of full dataset)
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model facebook/rag-sequence-nq \
    --dataset biencoder-nq-dev \
    --max-questions 100

# This completes in ~2-3 min instead of 15-20 min
# Cost: ~$0.10 instead of ~$1.50
```

**To run evaluations sequentially (slower but easier to monitor):**

```bash
# Run one at a time with confirmation between each
for dataset in biencoder-nq-dev biencoder-trivia-dev biencoder-webq-dev; do
    for model in facebook/rag-sequence-nq facebook/rag-token-nq; do
        echo "Running: $model on $dataset"
        modal run extensions/modal/modal_rag_eval.py::run_e2e --model "$model" --dataset "$dataset"
        read -p "Continue? (y/n) " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            break 2
        fi
    done
done
```

## Files Created

After successful Phase A execution:

```
rag/
├── extensions/local/data/dpr_data/
│   ├── biencoder-nq-dev.questions
│   ├── biencoder-nq-dev.pages
│   ├── biencoder-nq-dev.answers_qa
│   ├── biencoder-trivia-dev.questions
│   ├── biencoder-trivia-dev.pages
│   ├── biencoder-trivia-dev.answers_qa
│   ├── biencoder-webq-dev.questions
│   ├── biencoder-webq-dev.pages
│   ├── biencoder-webq-dev.answers_qa
│
└── extensions/results/phase_a/
    ├── rag-sequence-nq_biencoder-nq-dev_e2e_metrics.txt
    ├── rag-sequence-nq_biencoder-nq-dev_e2e_predictions.txt
    ├── rag-sequence-nq_biencoder-trivia-dev_e2e_metrics.txt
    ├── rag-sequence-nq_biencoder-trivia-dev_e2e_predictions.txt
    ├── rag-sequence-nq_biencoder-webq-dev_e2e_metrics.txt
    ├── rag-sequence-nq_biencoder-webq-dev_e2e_predictions.txt
    ├── rag-token-nq_biencoder-nq-dev_e2e_metrics.txt
    ├── rag-token-nq_biencoder-nq-dev_e2e_predictions.txt
    ├── rag-token-nq_biencoder-trivia-dev_e2e_metrics.txt
    ├── rag-token-nq_biencoder-trivia-dev_e2e_predictions.txt
    ├── rag-token-nq_biencoder-webq-dev_e2e_metrics.txt
    ├── rag-token-nq_biencoder-webq-dev_e2e_predictions.txt
    ├── table1_summary.txt
    ├── table1_results.json
    ├── table1_results.md
    ├── table1_comparison.png
    ├── table1_comparison.pdf
    ├── table1_delta.png
    └── summary_grid.png
```

**Total:** 28 files (9 data + 12 results + 7 analysis)

## Next Steps

After Phase A completes successfully:

1. **Document results in repository**
2. **Compare with paper Table 1**
3. **Decide on Phase B** (LoRA finetuning, optional, ~$3-5)

**Phase B entry point:**
```bash
# See extensions/modal/modal_lora_finetune.py and extensions/tools/prepare_msmarco_subset.py
```
