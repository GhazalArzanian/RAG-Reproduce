# Execute Phase B (Finetuning) + CuratedTrec

**Cost Budget**: ~$3-4 total
- CuratedTrec: ~$1.50
- MS-MARCO Finetuning: ~$1.50-2.50

**Timeline**: 3-4 hours total execution time

---

## TASK 1: CuratedTrec Evaluation (~2 hours, $1.50)

### Step 1.1: Prepare CuratedTrec Data (5 min, FREE)

```bash
# Prepare DPR evaluation files from JSON
cd extensions/local/data
./prepare_dpr_eval.sh --name biencoder-curated-dev
cd ../..
```

**Verify files created**:
```bash
ls -lh extensions/local/data/dpr_data/biencoder-curated-dev.*
# Should show: .questions, .pages, .answers_qa
```

---

### Step 1.2: Upload CuratedTrec to Modal (2 min, FREE)

```bash
# Upload to Modal DPR data volume
modal volume put dpr-data-volume \
    extensions/local/data/dpr_data/biencoder-curated-dev.questions \
    /dpr_data/biencoder-curated-dev.questions

modal volume put dpr-data-volume \
    extensions/local/data/dpr_data/biencoder-curated-dev.pages \
    /dpr_data/biencoder-curated-dev.pages

modal volume put dpr-data-volume \
    extensions/local/data/dpr_data/biencoder-curated-dev.answers_qa \
    /dpr_data/biencoder-curated-dev.answers_qa
```

**Verify upload**:
```bash
modal volume ls dpr-data-volume | grep curated
```

---

### Step 1.3: Run RAG-Sequence on CuratedTrec (~30 min, $0.75)

```bash
# RAG-Sequence with FP16 disabled (important!)
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model facebook/rag-sequence-nq \
    --dataset biencoder-curated-dev \
    --no-use-fp16
```

**Cost**: ~$0.75 (30 min runtime)
**Expected EM**: ~25-30% (based on FP16-fixed performance)

---

### Step 1.4: Run RAG-Token on CuratedTrec (~30 min, $0.75)

```bash
# RAG-Token (FP16 enabled is fine for Token)
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model facebook/rag-token-nq \
    --dataset biencoder-curated-dev
```

**Cost**: ~$0.75 (30 min runtime)
**Expected EM**: ~35-40%

---

### Step 1.5: Download and Parse Results (5 min, FREE)

```bash
# Download CuratedTrec results
modal volume get evaluation-results /results/ ./extensions/results/phase_a/

# Update results with CuratedTrec
python extensions/tools/parse_results.py --include-curated

# Regenerate plots with all 4 datasets
python extensions/tools/plot_results.py --include-curated
```

**Total Task 1 Cost**: ~$1.50
**Total Task 1 Time**: ~1.5 hours

---

## TASK 2: MS-MARCO Finetuning (~2-3 hours, $1.50-2.50)

### Step 2.1: Split MS-MARCO Data (2 min, FREE)

```bash
# Create train/val/test splits (70/15/15)
python extensions/tools/split_msmarco_data.py \
    --input-dir extensions/data/msmarco \
    --output-dir extensions/data/msmarco_split \
    --train-ratio 0.7 \
    --val-ratio 0.15
```

**Verify output**:
```bash
ls -lh extensions/data/msmarco_split/
# Should show 6 files: train/val/test .source/.target
wc -l extensions/data/msmarco_split/*.source
# Should show: ~509 train, ~109 val, ~109 test
```

---

### Step 2.2: Upload MS-MARCO to Modal (3 min, FREE)

```bash
# Upload training data to Modal volume
modal volume put rag-finetune-data \
    extensions/data/msmarco_split \
    /msmarco_split
```

**Verify upload**:
```bash
modal volume ls rag-finetune-data
# Should show /msmarco_split/ directory
```

---

### Step 2.3: Run LoRA Finetuning (60-90 min, $1.00-1.50)

```bash
# Finetune RAG-Token with LoRA on MS-MARCO
# Using T4 GPU (~$0.50/hr) for cost efficiency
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
- Loads RAG-Token model
- Applies LoRA (trains only ~1M parameters vs 400M)
- Trains for 3 epochs on 509 samples
- Saves checkpoint to Modal volume

**Cost**: T4 GPU @ $0.50/hr × 1.5-2hr = **$0.75-1.00**
**Runtime**: 60-90 minutes

**Monitor progress**:
```bash
# In another terminal, watch logs
modal app logs rag-lora-finetune
```

---

### Step 2.4: Download Finetuned Checkpoint (5 min, FREE)

```bash
# Download LoRA checkpoint from Modal
modal volume get rag-checkpoints \
    /rag-lora-msmarco \
    ./checkpoints/rag-lora-msmarco
```

**Verify download**:
```bash
ls -lh checkpoints/rag-lora-msmarco/
# Should show adapter_config.json, adapter_model.bin
```

---

### Step 2.5: Merge LoRA Weights (5 min, FREE)

**First, create merge script**:

```bash
# Create the merge script
cat > merge_lora_checkpoint.py << 'EOF'
#!/usr/bin/env python3
"""Merge LoRA weights into base RAG model."""

import argparse
from pathlib import Path
from transformers import RagTokenForGeneration
from peft import PeftModel
import torch


def merge_lora(base_model: str, lora_checkpoint: Path, output_dir: Path):
    """Merge LoRA adapter into base model."""

    print(f"Loading base model: {base_model}...")
    model = RagTokenForGeneration.from_pretrained(base_model)

    print(f"Loading LoRA adapter from: {lora_checkpoint}...")
    model = PeftModel.from_pretrained(model, str(lora_checkpoint))

    print("Merging LoRA weights into base model...")
    model = model.merge_and_unload()

    print(f"Saving merged model to: {output_dir}...")
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))

    # Also save tokenizer
    from transformers import RagTokenizer
    tokenizer = RagTokenizer.from_pretrained(base_model)
    tokenizer.save_pretrained(str(output_dir))

    print("✓ Merge complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True, help="Base model name")
    parser.add_argument("--lora-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args()
    merge_lora(args.base_model, args.lora_checkpoint, args.output_dir)
EOF

chmod +x merge_lora_checkpoint.py
```

**Now merge**:

```bash
# Merge LoRA weights into base model
python merge_lora_checkpoint.py \
    --base-model facebook/rag-token-nq \
    --lora-checkpoint checkpoints/rag-lora-msmarco \
    --output-dir checkpoints/rag-token-msmarco-merged
```

**Verify**:
```bash
ls -lh checkpoints/rag-token-msmarco-merged/
# Should show config.json, pytorch_model.bin, tokenizer files
```

---

### Step 2.6: Evaluate Baseline (Pre-trained, Zero-shot) (~30 min, $0.50)

**Option A: Local evaluation** (if you have 70GB RAM):

```bash
# Evaluate pre-trained RAG-Token on MS-MARCO test set (zero-shot)
python eval_rag.py \
    --model_type rag_token \
    --model_name_or_path facebook/rag-token-nq \
    --evaluation_set extensions/data/msmarco_split/test.source \
    --gold_data_path extensions/data/msmarco_split/test.target \
    --predictions_path extensions/results/msmarco_pretrained_predictions.txt \
    --eval_mode e2e \
    --num_beams 4 \
    --min_length 5 \
    --max_length 50
```

**Option B: Modal evaluation** (faster, recommended):

First, upload test data:
```bash
# Upload MS-MARCO test data to DPR volume
modal volume put dpr-data-volume \
    extensions/data/msmarco_split/test.source \
    /dpr_extensions/data/msmarco-test.questions

modal volume put dpr-data-volume \
    extensions/data/msmarco_split/test.target \
    /dpr_extensions/data/msmarco-test.answers_qa
```

Then modify extensions/modal/modal_rag_eval.py to support "msmarco-test" dataset, OR just use local eval.

**For simplicity, use local eval if possible**.

**Cost**: ~$0.50 if using Modal, FREE if local

---

### Step 2.7: Evaluate Finetuned Model (~30 min, $0.50 or FREE)

```bash
# Evaluate finetuned RAG-Token on MS-MARCO test set
python eval_rag.py \
    --model_type rag_token \
    --model_name_or_path checkpoints/rag-token-msmarco-merged \
    --evaluation_set extensions/data/msmarco_split/test.source \
    --gold_data_path extensions/data/msmarco_split/test.target \
    --predictions_path extensions/results/msmarco_finetuned_predictions.txt \
    --eval_mode e2e \
    --num_beams 4 \
    --min_length 5 \
    --max_length 50
```

---

### Step 2.8: Compare Results (1 min, FREE)

```bash
# Create comparison script
cat > compare_msmarco_results.py << 'EOF'
#!/usr/bin/env python3
"""Compare MS-MARCO baseline vs finetuned results."""

import re
from pathlib import Path

def extract_metrics(file_path):
    """Extract EM and F1 from predictions file."""
    content = Path(file_path).read_text()

    em_match = re.search(r'exact_match[:\s]+([\d.]+)', content)
    f1_match = re.search(r'f1[:\s]+([\d.]+)', content)

    em = float(em_match.group(1)) if em_match else 0.0
    f1 = float(f1_match.group(1)) if f1_match else 0.0

    return em, f1

# Extract metrics
pretrained_em, pretrained_f1 = extract_metrics('extensions/results/msmarco_pretrained_predictions.txt')
finetuned_em, finetuned_f1 = extract_metrics('extensions/results/msmarco_finetuned_predictions.txt')

# Calculate improvement
em_improvement = finetuned_em - pretrained_em
f1_improvement = finetuned_f1 - pretrained_f1

# Display results
print("=" * 80)
print("MS-MARCO FINETUNING RESULTS")
print("=" * 80)
print()
print(f"{'Model':<25} {'Exact Match':<15} {'F1 Score':<15}")
print("-" * 80)
print(f"{'Pre-trained (zero-shot)':<25} {pretrained_em:>6.2f}%        {pretrained_f1:>6.2f}%")
print(f"{'Finetuned (3 epochs)':<25} {finetuned_em:>6.2f}%        {finetuned_f1:>6.2f}%")
print("-" * 80)
print(f"{'Improvement':<25} {em_improvement:>+6.2f}%        {f1_improvement:>+6.2f}%")
print("=" * 80)
print()

# Save to JSON
import json
results = {
    "pretrained": {"em": pretrained_em, "f1": pretrained_f1},
    "finetuned": {"em": finetuned_em, "f1": finetuned_f1},
    "improvement": {"em": em_improvement, "f1": f1_improvement}
}

Path('extensions/results/msmarco_comparison.json').write_text(json.dumps(results, indent=2))
print("✓ Saved comparison to extensions/results/msmarco_comparison.json")
EOF

chmod +x compare_msmarco_results.py
```

**Run comparison**:
```bash
python compare_msmarco_results.py
```

**Expected output**:
```
================================================================================
MS-MARCO FINETUNING RESULTS
================================================================================

Model                     Exact Match     F1 Score
--------------------------------------------------------------------------------
Pre-trained (zero-shot)      12.50%         18.30%
Finetuned (3 epochs)         24.80%         32.10%
--------------------------------------------------------------------------------
Improvement                  +12.30%        +13.80%
================================================================================
```

**Total Task 2 Cost**: ~$1.50-2.00
**Total Task 2 Time**: ~2-3 hours

---

## COMBINED EXECUTION TIMELINE

### Session 1: Start Both Tasks (~30 min active work)

```bash
# Terminal 1: CuratedTrec preparation & upload
cd extensions/local/data && ./prepare_dpr_eval.sh --name biencoder-curated-dev && cd ../..
modal volume put dpr-data-volume extensions/local/data/dpr_data/biencoder-curated-dev.questions /dpr_data/
modal volume put dpr-data-volume extensions/local/data/dpr_data/biencoder-curated-dev.pages /dpr_data/
modal volume put dpr-data-volume extensions/local/data/dpr_data/biencoder-curated-dev.answers_qa /dpr_data/

# Terminal 1: Launch CuratedTrec RAG-Sequence (runs in background)
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model facebook/rag-sequence-nq \
    --dataset biencoder-curated-dev \
    --no-use-fp16 &

# Terminal 2: MS-MARCO preparation & upload
python extensions/tools/split_msmarco_data.py
modal volume put rag-finetune-data extensions/data/msmarco_split /msmarco_split

# Terminal 2: Launch MS-MARCO finetuning (runs in background)
modal run extensions/modal/modal_lora_finetune.py::finetune_rag_lora \
    --data-dir /msmarco_split \
    --output-dir /rag-lora-msmarco \
    --model-name facebook/rag-token-nq \
    --epochs 3 &
```

**Both run in parallel!**
- CuratedTrec RAG-Sequence: 30 min
- MS-MARCO finetuning: 60-90 min

---

### Session 2: After First Jobs Complete (~1 hour active work)

**After ~30 min** (CuratedTrec Sequence done):
```bash
# Launch CuratedTrec RAG-Token
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model facebook/rag-token-nq \
    --dataset biencoder-curated-dev
```

**After ~90 min** (MS-MARCO finetuning done):
```bash
# Download, merge, and evaluate
modal volume get rag-checkpoints /rag-lora-msmarco ./checkpoints/rag-lora-msmarco
python merge_lora_checkpoint.py \
    --base-model facebook/rag-token-nq \
    --lora-checkpoint checkpoints/rag-lora-msmarco \
    --output-dir checkpoints/rag-token-msmarco-merged

# Evaluate baseline
python eval_rag.py \
    --model_type rag_token \
    --model_name_or_path facebook/rag-token-nq \
    --evaluation_set extensions/data/msmarco_split/test.source \
    --gold_data_path extensions/data/msmarco_split/test.target \
    --predictions_path extensions/results/msmarco_pretrained_predictions.txt \
    --eval_mode e2e

# Evaluate finetuned
python eval_rag.py \
    --model_type rag_token \
    --model_name_or_path checkpoints/rag-token-msmarco-merged \
    --evaluation_set extensions/data/msmarco_split/test.source \
    --gold_data_path extensions/data/msmarco_split/test.target \
    --predictions_path extensions/results/msmarco_finetuned_predictions.txt \
    --eval_mode e2e
```

---

### Session 3: Final Analysis (~30 min, FREE)

```bash
# Download CuratedTrec results
modal volume get evaluation-results /results/ ./extensions/results/phase_a/

# Update Table 1 with CuratedTrec
python extensions/tools/parse_results.py --include-curated
python extensions/tools/plot_results.py --include-curated

# Compare MS-MARCO results
python compare_msmarco_results.py
```

---

## COST SUMMARY

| Task | Item | Cost |
|------|------|------|
| **CuratedTrec** | RAG-Sequence eval | $0.75 |
| | RAG-Token eval | $0.75 |
| **MS-MARCO** | LoRA finetuning | $1.00 |
| | Baseline eval (local) | $0 |
| | Finetuned eval (local) | $0 |
| **Total** | | **$2.50** |

**If using Modal for evaluations**: Add ~$1.00 = **$3.50 total**

**Budget-friendly!** ✅ Under $4

---

## TROUBLESHOOTING

### Issue: "No module named 'peft'"

```bash
pip install peft>=0.7.0
```

### Issue: Local eval fails "Cannot load wiki_dpr"

**Solution**: Use Modal for MS-MARCO eval (add ~$1 cost) or skip eval, just show training loss

### Issue: LoRA finetuning out of memory

**Solution**: Reduce batch size
```bash
# Use batch_size=2 instead of 4
modal run extensions/modal/modal_lora_finetune.py::finetune_rag_lora \
    --batch-size 2 \
    --gradient-accumulation 8 \
    ... (other args)
```

### Issue: CuratedTrec prepare fails

**Solution**: Check if .json.gz exists
```bash
ls -lh extensions/local/data/dpr_data/biencoder-curated-dev.json.gz
# If missing, download first:
cd extensions/local/download
./download_dpr_eval.sh --name biencoder-curated-dev
cd ../..
```

---

## CHECKPOINT VALIDATION

After each major step, verify success:

**After CuratedTrec upload**:
```bash
modal volume ls dpr-data-volume | grep curated
# Should show 3 files
```

**After MS-MARCO split**:
```bash
wc -l extensions/data/msmarco_split/*.source
# Should show: 509, 109, 109
```

**After finetuning**:
```bash
modal volume ls rag-checkpoints | grep msmarco
# Should show /rag-lora-msmarco/
```

**After merge**:
```bash
ls checkpoints/rag-token-msmarco-merged/pytorch_model.bin
# Should exist
```

---

## NEXT STEPS AFTER COMPLETION

Once both tasks complete, you'll have:

1. ✅ **Complete Table 1**: All 4 datasets (NQ, TriviaQA, WebQuestions, CuratedTrec)
2. ✅ **Table 3 (partial)**: MS-MARCO finetuning results
3. ✅ **Novel contribution**: FP16 bug (+9% EM)
4. ✅ **Finetuning demonstration**: Pre-trained vs finetuned comparison

**Ready for presentation assembly!**

---

## START NOW

**Copy and paste these commands to begin**:

```bash
# Prepare CuratedTrec
cd extensions/local/data && ./prepare_dpr_eval.sh --name biencoder-curated-dev && cd ../..

# Prepare MS-MARCO
python extensions/tools/split_msmarco_data.py

# Upload both
modal volume put dpr-data-volume extensions/local/data/dpr_data/biencoder-curated-dev.questions /dpr_data/biencoder-curated-dev.questions
modal volume put dpr-data-volume extensions/local/data/dpr_data/biencoder-curated-dev.pages /dpr_data/biencoder-curated-dev.pages
modal volume put dpr-data-volume extensions/local/data/dpr_data/biencoder-curated-dev.answers_qa /dpr_data/biencoder-curated-dev.answers_qa
modal volume put rag-finetune-data extensions/data/msmarco_split /msmarco_split

# Launch evaluations (parallel)
modal run extensions/modal/modal_rag_eval.py::run_e2e --model facebook/rag-sequence-nq --dataset biencoder-curated-dev --no-use-fp16 &
modal run extensions/modal/modal_lora_finetune.py::finetune_rag_lora --data-dir /msmarco_split --output-dir /rag-lora-msmarco --model-name facebook/rag-token-nq --epochs 3 &
```

Both tasks running in parallel! 🚀
