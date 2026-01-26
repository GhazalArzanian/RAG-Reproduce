# Next Steps: K-Value Ablation + MS-MARCO

**Status**: FP16 diagnostic complete ✅ (+9% EM improvement!)

**Ready to proceed with**:
1. K-value ablation study (code patched and ready)
2. MS-MARCO dataset download (HuggingFace method)

---

## 🎯 Task 1: K-Value Ablation (High Priority)

### What Was Done

✅ **Code patched**: Added `--n-docs` parameter to `extensions/modal/modal_rag_eval.py`
✅ **Scripts created**:
  - `extensions/tools/run_k_ablation.sh` - Orchestration script
  - `extensions/tools/parse_k_ablation.py` - Results parser
  - `extensions/tools/plot_k_ablation.py` - Visualization

### How to Run

**Option A: Automated (Recommended)**

```bash
# Run all k-values in parallel (~35 min, $3.50)
chmod +x extensions/tools/run_k_ablation.sh
./extensions/tools/run_k_ablation.sh
```

**Option B: Manual (More Control)**

```bash
# Launch each k-value evaluation in parallel
modal run extensions/modal/modal_rag_eval.py::run_e2e --model facebook/rag-token-nq --dataset biencoder-nq-dev --n-docs 1 &
modal run extensions/modal/modal_rag_eval.py::run_e2e --model facebook/rag-token-nq --dataset biencoder-nq-dev --n-docs 3 &
modal run extensions/modal/modal_rag_eval.py::run_e2e --model facebook/rag-token-nq --dataset biencoder-nq-dev --n-docs 5 &
modal run extensions/modal/modal_rag_eval.py::run_e2e --model facebook/rag-token-nq --dataset biencoder-nq-dev --n-docs 10 &
modal run extensions/modal/modal_rag_eval.py::run_e2e --model facebook/rag-token-nq --dataset biencoder-nq-dev --n-docs 20 &

# Wait for all to complete
wait
```

### After Completion (~35 minutes)

**Download results**:
```bash
# Download all results
modal volume get evaluation-results /results/ ./extensions/results/k_ablation_raw/

# Organize by k-value (manual step - move files to k_1/, k_3/, etc.)
mkdir -p extensions/results/k_ablation/{k_1,k_3,k_5,k_10,k_20}

# Move each timestamped result to appropriate k_X directory
# Example:
# mv extensions/results/k_ablation_raw/20260125_HHMMSS_rag-token-nq_..._n-docs-1 extensions/results/k_ablation/k_1/
# (Repeat for each k-value)
```

**Parse results**:
```bash
python extensions/tools/parse_k_ablation.py \
    --results-dir extensions/results/k_ablation \
    --output extensions/results/k_ablation_summary.json
```

**Generate plot**:
```bash
python extensions/tools/plot_k_ablation.py \
    --data extensions/results/k_ablation_summary.json \
    --output extensions/results/k_ablation_chart.png
```

**Expected Output**:
- `k_ablation_summary.json` - Parsed results with optimal k
- `k_ablation_chart.png` - Publication-quality plot
- `k_ablation_chart.pdf` - Vector format for slides

---

## 📊 Task 2: MS-MARCO Download (Medium Priority)

### What Was Done

✅ **Script created**: `extensions/tools/download_msmarco_hf.py` - Downloads via HuggingFace
✅ **Bypasses**: Azure blob storage access issues

### How to Run

```bash
# Download 5,000 training + 500 dev samples (~10-15 minutes)
python extensions/tools/download_msmarco_hf.py \
    --output-dir extensions/data/msmarco \
    --num-samples 5000 \
    --dev-samples 500
```

**What this does**:
1. Downloads MS-MARCO v2.1 from HuggingFace
2. Saves datasets to disk (extensions/data/msmarco/train, extensions/data/msmarco/dev)
3. Converts to RAG format (.source/.target files)
4. Creates dataset_info.json with stats

**Expected files**:
```
extensions/data/msmarco/
├── train/              (HuggingFace dataset format)
├── dev/                (HuggingFace dataset format)
├── train.source        (5,000 questions)
├── train.target        (5,000 answers)
├── dev.source          (500 questions)
├── dev.target          (500 answers)
└── dataset_info.json   (stats)
```

### If Download Fails

**Alternative dataset names to try**:
```python
# In extensions/tools/download_msmarco_hf.py, try these alternatives:
load_dataset("microsoft/ms_marco", "v2.1", ...)
load_dataset("ms_marco", "v2.1", ...)
load_dataset("ms_marco", "v1.1", ...)  # Fallback to v1.1
```

**Or use different dataset entirely**:
- SQuAD 2.0 (easier to download)
- NaturalQuestions (already have dev set)
- Skip Phase B entirely (focus on ablations)

---

## 🎯 Recommended Execution Order

**Today (Saturday)**:
1. ✅ Start k-value ablation (~35 min run time, can run overnight)
2. ⏳ While running: Start MS-MARCO download (~15 min)
3. ⏳ Parse k-value results when complete
4. ⏳ Generate k-value plot

**Tomorrow (Sunday)**:
5. Review k-value findings
6. Decide on Phase B continuation (MS-MARCO finetuning vs skip)
7. Start failure mode analysis (free, uses existing results)

---

## 💰 Cost Tracking

| Task | Status | Cost | Time |
|------|--------|------|------|
| FP16 diagnostic | ✅ Complete | $1.50 | 84 min |
| K-value ablation (5 runs) | ⏳ Pending | $3.50 | 35 min |
| MS-MARCO download | ⏳ Pending | $0 (free) | 15 min |
| **Total so far** | | **$5.00** | |

**Remaining budget**: ~$16-20 for additional ablations/experiments

---

## 🐛 Troubleshooting

### K-Value Ablation

**Issue**: "Error: no attribute 'n_docs'"
**Solution**: Make sure you edited `extensions/modal/modal_rag_eval.py` correctly. Check:
```bash
grep "n_docs: int = 5" extensions/modal/modal_rag_eval.py
# Should show 2 matches (evaluate_e2e and run_e2e functions)
```

**Issue**: Results don't show different k-values
**Solution**: The results are saved with timestamps, not k-values. You need to manually organize them into k_1/, k_3/, etc. directories based on when you launched each run.

### MS-MARCO Download

**Issue**: "Dataset 'ms_marco' not found"
**Solution**: Try alternative name:
```python
dataset = load_dataset("microsoft/ms_marco", "v2.1", split="train")
```

**Issue**: "Rate limit exceeded"
**Solution**: Wait a few minutes and retry, or use smaller sample size:
```bash
python extensions/tools/download_msmarco_hf.py --num-samples 1000 --dev-samples 100
```

---

## 📋 Quick Command Reference

```bash
# K-VALUE ABLATION
./extensions/tools/run_k_ablation.sh                           # Start ablation
modal volume get evaluation-results ...       # Download results
python extensions/tools/parse_k_ablation.py                    # Parse results
python extensions/tools/plot_k_ablation.py                     # Generate plot

# MS-MARCO DOWNLOAD
python extensions/tools/download_msmarco_hf.py                 # Download dataset
ls extensions/data/msmarco/                              # Verify files

# CHECK STATUS
modal app logs rag-evaluation                 # View Modal logs
modal volume ls evaluation-results            # List results on Modal
```

---

## 🎉 What You Have So Far

✅ **Phase A Complete**: 8 evaluations, Table 1 baseline
✅ **FP16 Diagnostic**: Major bug found and fixed (+9% EM)
✅ **Infrastructure Ready**: Code patched for k-value testing
✅ **Scripts Ready**: Download, parse, plot scripts created

**Ready to execute**:
- K-value ablation (Novel contribution #1)
- MS-MARCO download (Phase B preparation)

---

## 🚀 Start Now!

**Immediate command to run**:
```bash
# Launch k-value ablation (can run in background)
./extensions/tools/run_k_ablation.sh

# While that runs, start MS-MARCO download
python extensions/tools/download_msmarco_hf.py --num-samples 5000 --dev-samples 500
```

Both tasks can run in parallel!

---

## 📞 Need Help?

Check these files for details:
- `FP16_DIAGNOSTIC_RESULTS.md` - Complete FP16 analysis
- `SIMPLIFIED_ABLATION_PLAN.md` - Full ablation roadmap
- `HYBRID_EXECUTION_PLAN.md` - Original hybrid plan (for reference)
- `ABLATIONS_VS_PHASE_B.md` - Decision guide

**Next update**: After k-value ablation completes (~35 min)
