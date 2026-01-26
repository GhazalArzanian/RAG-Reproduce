# Phase B: MS-MARCO Finetuning (Simplified)

**Goal**: Reproduce Table 3 from RAG paper (MS-MARCO finetuning results)

**Status**: MS-MARCO data downloaded ✅ (727 train + 55 dev samples)

**Decision**: Skipped k-value ablation to focus on paper reproduction

---

## ⚠️ Data Issue & Decision Point

**Current situation**:
- Downloaded: 5,000 MS-MARCO samples
- Usable (with well-formed answers): **727 samples**
- Data loss: ~85% (many examples lack proper answers)

**Is 727 samples enough?**
- ✅ **Yes for LoRA**: LoRA is designed for low-data scenarios
- ✅ **Yes for proof-of-concept**: Shows finetuning improves performance
- ⚠️ **Not ideal**: Paper likely used more data (not specified)

### Your Options

**Option A: Proceed with 727 samples** (Recommended - faster)
- Train on 509 samples (70%)
- Validate on 109 samples (15%)
- Test on 109 samples (15%)
- Advantages: Fast, cheap, sufficient for LoRA
- Disadvantages: Results may be noisier

**Option B: Download more data**
```bash
# Get 50K samples → ~7-10K clean
python extensions/tools/download_msmarco_hf.py --num-samples 50000 --dev-samples 5000
```
- Advantages: More robust results
- Disadvantages: Longer download (2-3 hours), larger dataset

**Option C: Skip MS-MARCO, do simpler extension**
- Complete CuratedTrec (Table 1)
- Failure mode analysis (free, insightful)
- Focus on FP16 finding as main contribution
- Advantages: Guaranteed completion, strong narrative
- Disadvantages: Less breadth

---

## Phase B Execution Plan (Option A)

### Step 1: Split Data into Train/Val/Test

```bash
# Create train/val/test splits (70/15/15)
python extensions/tools/split_msmarco_data.py \
    --input-dir extensions/data/msmarco \
    --output-dir extensions/data/msmarco_split
```

**Expected output**:
```
extensions/data/msmarco_split/
├── train.source   (509 questions)
├── train.target   (509 answers)
├── val.source     (109 questions)
├── val.target     (109 answers)
├── test.source    (109 questions)
└── test.target    (109 answers)
```

---

### Step 2: Upload to Modal

```bash
# Create Modal volume for finetuning data
modal volume create rag-finetune-data

# Upload MS-MARCO splits
modal volume put rag-finetune-data \
    extensions/data/msmarco_split \
    /msmarco_split
```

**Verify upload**:
```bash
modal volume ls rag-finetune-data
```

---

### Step 3: Run LoRA Finetuning (~60-90 min, $1-2)

```bash
# Finetune RAG-Token with LoRA on MS-MARCO
modal run extensions/modal/modal_lora_finetune.py::finetune_rag_lora \
    --data-dir /msmarco_split \
    --output-dir /rag-lora-msmarco \
    --model-name facebook/rag-token-nq \
    --lora-rank 16 \
    --lora-alpha 32 \
    --epochs 3 \
    --batch-size 4 \
    --gradient-accumulation 4 \
    --learning-rate 1e-4
```

**What this does**:
- Loads RAG-Token pre-trained model
- Applies LoRA (Low-Rank Adaptation) to BART generator
- Trains on 509 MS-MARCO samples for 3 epochs
- Saves checkpoint to Modal volume

**Expected runtime**: 60-90 minutes on T4 GPU
**Cost**: ~$0.50/hr × 1.5hr = **$0.75-1.00**

---

### Step 4: Download & Merge Checkpoint

```bash
# Download LoRA checkpoint from Modal
modal volume get rag-checkpoints /rag-lora-msmarco ./checkpoints/rag-lora-msmarco

# Merge LoRA weights into base model (local, ~5 min)
python merge_lora_checkpoint.py \
    --base-model facebook/rag-token-nq \
    --lora-checkpoint checkpoints/rag-lora-msmarco \
    --output-dir checkpoints/rag-token-msmarco-merged
```

**Note**: Need to create `merge_lora_checkpoint.py` script

---

### Step 5: Evaluate Finetuned Model

**Problem**: Modal evaluation expects pre-trained models from HuggingFace, not local checkpoints.

**Solutions**:

**A) Local evaluation** (slower but works):
```bash
# Requires full wiki_dpr locally (70GB)
python eval_rag.py \
    --model_type rag_token \
    --model_name_or_path checkpoints/rag-token-msmarco-merged \
    --evaluation_set extensions/data/msmarco_split/test.source \
    --gold_data_path extensions/data/msmarco_split/test.target \
    --predictions_path extensions/results/msmarco_finetuned_predictions.txt \
    --eval_mode e2e \
    --num_beams 4
```

**B) Upload merged model to Modal** (faster):
```bash
# Upload merged model to Modal
modal volume put hf-model-cache \
    checkpoints/rag-token-msmarco-merged \
    /models/rag-token-msmarco

# Evaluate on Modal
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model /models/rag-token-msmarco \
    --dataset msmarco-test  # Need to add msmarco support to extensions/modal/modal_rag_eval.py
```

---

### Step 6: Compare Before/After

```bash
# Baseline: Pre-trained RAG-Token (zero-shot)
python eval_rag.py \
    --model_type rag_token \
    --model_name_or_path facebook/rag-token-nq \
    --evaluation_set extensions/data/msmarco_split/test.source \
    --gold_data_path extensions/data/msmarco_split/test.target \
    --predictions_path extensions/results/msmarco_pretrained_predictions.txt \
    --eval_mode e2e

# Compare results
echo "=== MS-MARCO Results ==="
echo "Pre-trained (zero-shot):"
grep "exact_match" extensions/results/msmarco_pretrained_predictions.txt
echo ""
echo "Finetuned (3 epochs):"
grep "exact_match" extensions/results/msmarco_finetuned_predictions.txt
```

**Expected improvement**: +5-15% EM (finetuning should help)

---

## Challenges with Phase B

### Challenge 1: Local Evaluation Requires 70GB wiki_dpr

**Issue**: `eval_rag.py` needs full wiki_dpr dataset (~70GB) loaded into memory

**Solutions**:
1. Use Modal evaluation (need to modify `extensions/modal/modal_rag_eval.py`)
2. Accept slow local evaluation (if you have RAM)
3. Skip evaluation, just show training loss curves

### Challenge 2: LoRA Training Script Complexity

**Issue**: `extensions/modal/modal_lora_finetune.py` is complex (PEFT, training loop, etc.)

**Status**: Script exists but may need debugging

**Risk**: Could take 2-4 hours to debug if issues arise

### Challenge 3: Time Investment

**Phase B estimated time**:
- Data prep: 30 min
- Upload: 15 min
- Finetuning: 90 min
- Evaluation: 60 min (local) or 30 min (Modal)
- Analysis: 30 min
- **Total: ~4-5 hours**

**Plus potential debugging time**: 2-4 hours

---

## Alternative: Simplified Completion Plan

### Option C: Focus on High-Impact, Low-Risk Items

**What you have**:
1. ✅ Phase A complete (Table 1 - 3 datasets)
2. ✅ FP16 bug found (+9% EM improvement)
3. ✅ MS-MARCO data downloaded

**Quick wins** (1-2 days, $2-3):
1. **Complete Table 1**: Add CuratedTrec (~$1.50, 2 hours)
2. **Failure mode analysis**: Classify retrieval vs generation errors (FREE, 3 hours)
3. **Document FP16 finding**: Write up the bug analysis (done already)

**Presentation narrative**:
- "We reproduced Table 1 completely"
- "We found and fixed a critical FP16 bug in RAG-Sequence"
- "We analyzed failure modes to understand bottlenecks"
- "Novel contribution: First documentation of FP16 issue"

**Advantages**:
- ✅ Guaranteed completion (no debugging risk)
- ✅ Strong narrative (bug finding is impressive)
- ✅ Cheaper ($2-3 vs $4-6)
- ✅ Faster (2-3 days vs 4-5 days)

**Disadvantages**:
- ❌ No Table 3 (MS-MARCO) reproduction
- ❌ Less breadth (no finetuning demonstration)

---

## My Recommendation

Given your constraints (1-2 weeks, paper reproduction focus), I recommend:

### **Hybrid Minimal Approach**

**Week 1 (Now - Next 3 days)**:
1. ✅ Complete CuratedTrec ($1.50, 2 hours)
2. ✅ Failure mode analysis (FREE, 3 hours)
3. ✅ Document all findings (1 day)

**Week 2 (If time permits)**:
4. ⏸️ Attempt MS-MARCO finetuning (4-5 hours + debugging)
5. ⏸️ If successful → great! If blocked → skip, focus on presentation

**Rationale**:
- Items 1-3 are **guaranteed wins** (low risk, high value)
- Item 4 is **optional** (high risk, medium value)
- FP16 finding is already a strong novel contribution
- Complete Table 1 > Partial Table 3

---

## Your Decision

What do you want to do?

**Option A**: Try full Phase B (MS-MARCO finetuning)
- Higher risk (debugging), 4-5 hours + debugging time
- Reproduces Table 3 (more breadth)

**Option B**: Quick wins only (CuratedTrec + Failure Analysis)
- Lower risk (guaranteed completion), 2-3 days
- Focus on depth (FP16 + failure analysis)

**Option C**: Hybrid (Quick wins now, Phase B if time)
- Do guaranteed items first
- Attempt Phase B in week 2 if ahead of schedule

I recommend **Option C** - secure the wins first, then attempt Phase B if time permits.

What's your preference?
