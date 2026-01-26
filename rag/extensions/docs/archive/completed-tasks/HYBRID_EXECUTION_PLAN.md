# Hybrid Execution Plan (Option B)

**Goal**: Phase B (Tables 3-4) + Quick Ablations (k-value + failure analysis)

**Timeline**: 7-10 days
**Estimated Cost**: $8-12
**Status**: Ready to execute (uses existing Modal volumes)

---

## ✅ Prerequisites (Already Done)

Your existing Modal setup:
- ✅ `wiki-dpr-dataset` volume (~70GB, 21M passages)
- ✅ `faiss-index-cache` volume (6GB FAISS index)
- ✅ `hf-model-cache` volume (~10GB models)
- ✅ `evaluation-results` volume (Phase A results)
- ✅ `dpr-data-volume` (DPR evaluation datasets)

**All of these will be reused - no new setup needed!**

---

## 📋 Execution Roadmap

### Phase 1: FP16 Diagnostic (Today, $1.50)
**Status**: In progress (you're running this now)

### Phase 2: Phase B - MS-MARCO (Days 1-2, $2-3)
**Goal**: Reproduce Table 3 from paper

### Phase 3: Phase B - FEVER (Days 3-4, $2-3)
**Goal**: Reproduce Table 4 from paper

### Phase 4: K-Value Ablation (Days 5-6, $3-4)
**Goal**: Novel contribution - optimize retrieval depth

### Phase 5: Failure Mode Analysis (Day 7, $0)
**Goal**: Deep insight into RAG errors

### Phase 6: Presentation (Days 8-10, $0)
**Goal**: Assemble findings into slides

---

## PHASE 1: FP16 Diagnostic (In Progress)

### Command Fix

**What you tried**:
```bash
# This doesn't work (boolean parsing issue)
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --use-fp16 false  ❌
```

**Correct command**:
```bash
# Try this instead
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model facebook/rag-sequence-nq \
    --dataset biencoder-nq-dev \
    --no-use-fp16  ✅
```

### What This Tests
- If FP16 precision is causing RAG-Sequence garbage outputs
- Expected: EM improves from 18.4% → ~30-35%
- If not: RAG-Sequence has deeper bug, we focus on RAG-Token

### While It Runs (~35 min)
- Start downloading MS-MARCO data (Phase 2 prep)
- Review the hybrid plan below

---

## PHASE 2: MS-MARCO Finetuning (Days 1-2)

### Goal: Reproduce Table 3 from Paper

**Paper result**: RAG improves on MS-MARCO after finetuning
**Our task**: Finetune RAG-Token on 5K MS-MARCO samples, evaluate

### Step 2.1: Download MS-MARCO Data (~30 min, FREE)

```bash
# Create data directory
mkdir -p extensions/data/msmarco

# Download MS-MARCO v2.1 training data (~5GB)
cd extensions/data/msmarco
wget https://msmarco.blob.core.windows.net/msmarco/train_v2.1.json.gz
wget https://msmarco.blob.core.windows.net/msmarco/dev_v2.1.json.gz

# Extract
gunzip train_v2.1.json.gz
gunzip dev_v2.1.json.gz

cd ../..
```

**While downloading**: Continue reading the plan

---

### Step 2.2: Prepare MS-MARCO Subset (~10 min, FREE)

```bash
# Create 5K training subset for cost-efficient finetuning
python extensions/tools/prepare_msmarco_subset.py \
    --train-path extensions/data/msmarco/train_v2.1.json \
    --dev-path extensions/data/msmarco/dev_v2.1.json \
    --output-dir extensions/data/msmarco_subset \
    --train-samples 5000 \
    --dev-samples 500
```

**Output**:
```
extensions/data/msmarco_subset/
├── train.source  (5,000 questions)
├── train.target  (5,000 answers)
├── val.source    (500 questions)
├── val.target    (500 answers)
├── test.source   (500 questions)
└── test.target   (500 answers)
```

---

### Step 2.3: Upload Data to Modal (~5 min, $0.10)

```bash
# Upload to Modal volume
modal volume put rag-finetune-data \
    extensions/data/msmarco_subset \
    /msmarco_subset
```

**Verify upload**:
```bash
modal volume ls rag-finetune-data
# Should show: /msmarco_subset/train.source, etc.
```

---

### Step 2.4: LoRA Finetuning (~90 min, $1-2)

```bash
# Finetune RAG-Token with LoRA (T4 GPU)
modal run extensions/modal/modal_lora_finetune.py::finetune_rag_lora \
    --data-dir /msmarco_subset \
    --output-dir /rag-lora-msmarco \
    --model-name facebook/rag-token-nq \
    --lora-rank 16 \
    --lora-alpha 32 \
    --epochs 1 \
    --batch-size 2 \
    --gradient-accumulation 8 \
    --learning-rate 1e-4
```

**What this does**:
- Loads RAG-Token model (~1.5GB)
- Applies LoRA to BART generator (only trains ~1M params)
- Trains for 1 epoch on 5K samples
- Saves checkpoint to `/checkpoints/rag-lora-msmarco`

**Expected output**:
```
Epoch 1/1: 100%|████████| 312/312 [1:15:32<00:00, 14.5s/batch]
Train Loss: 2.34
Val Loss: 2.12
Saving checkpoint to /checkpoints/rag-lora-msmarco
```

**Cost**: T4 GPU @ ~$0.50/hr × 1.5hr = **~$0.75-1.00**

---

### Step 2.5: Evaluate Finetuned Model (~30 min, $1)

Now we need to add an evaluation function for the finetuned model. But wait - let me check if `extensions/modal/modal_rag_eval.py` already supports custom checkpoints...

Actually, let's use a simpler approach: Merge LoRA weights back into base model, then evaluate normally.

```bash
# Download finetuned checkpoint
modal volume get rag-checkpoints /rag-lora-msmarco ./checkpoints/rag-lora-msmarco

# Merge LoRA weights (local, ~5 min)
python merge_lora_checkpoint.py \
    --base-model facebook/rag-token-nq \
    --lora-checkpoint checkpoints/rag-lora-msmarco \
    --output-dir checkpoints/rag-token-msmarco-merged

# Upload merged model
modal volume put hf-model-cache \
    checkpoints/rag-token-msmarco-merged \
    /models/rag-token-msmarco-merged

# Evaluate on MS-MARCO dev set
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model /models/rag-token-msmarco-merged \
    --dataset msmarco-dev
```

**Problem**: We need to add MS-MARCO evaluation support to `extensions/modal/modal_rag_eval.py`.

**Simpler alternative**: Use local evaluation for MS-MARCO:

```bash
# Download merged model
modal volume get hf-model-cache /models/rag-token-msmarco-merged ./models/rag-token-msmarco-merged

# Evaluate locally (requires full wiki_dpr, slow but works)
python eval_rag.py \
    --model_type rag_token \
    --model_name_or_path ./models/rag-token-msmarco-merged \
    --evaluation_set extensions/data/msmarco_subset/test.source \
    --gold_data_path extensions/data/msmarco_subset/test.target \
    --predictions_path extensions/results/msmarco_finetuned_predictions.txt \
    --eval_mode e2e \
    --num_beams 4
```

**Expected result**: EM and F1 on MS-MARCO test set (500 questions)

---

### Step 2.6: Compare Before/After Finetuning

```bash
# Baseline: Evaluate pre-trained RAG-Token on MS-MARCO
python eval_rag.py \
    --model_type rag_token \
    --model_name_or_path facebook/rag-token-nq \
    --evaluation_set extensions/data/msmarco_subset/test.source \
    --gold_data_path extensions/data/msmarco_subset/test.target \
    --predictions_path extensions/results/msmarco_pretrained_predictions.txt \
    --eval_mode e2e

# Compare
echo "=== MS-MARCO Results ==="
echo "Pre-trained:"
grep -E "exact_match|f1" extensions/results/msmarco_pretrained_predictions.txt
echo "Finetuned:"
grep -E "exact_match|f1" extensions/results/msmarco_finetuned_predictions.txt
```

**Phase 2 Deliverable**: Table 3 reproduction showing finetuning improves MS-MARCO performance

---

## PHASE 3: FEVER Fact Verification (Days 3-4)

### Goal: Reproduce Table 4 from Paper

**Paper result**: RAG can classify SUPPORTS/REFUTES/NOT ENOUGH INFO
**Our task**: Finetune RAG as 3-way classifier

### Challenge: Classification vs Generation

**Problem**: RAG is a generation model, but FEVER is classification.

**Paper's approach**: Generate "SUPPORTS", "REFUTES", or "NOT ENOUGH INFO" as text, then match.

**Our approach**: Same - train RAG to generate the label as text.

---

### Step 3.1: Download FEVER Data (~5 min, FREE)

```bash
# Download FEVER dataset
mkdir -p data/fever
cd data/fever

# FEVER train/dev/test (paper format)
wget https://fever.ai/download/fever/train.jsonl
wget https://fever.ai/download/fever/dev.jsonl
# Test set labels not public

cd ../..
```

---

### Step 3.2: Prepare FEVER for RAG (~10 min, FREE)

Need to create a script to convert FEVER format to RAG format:

```bash
# Convert FEVER to .source/.target format
python prepare_fever_for_rag.py \
    --train-path data/fever/train.jsonl \
    --dev-path data/fever/dev.jsonl \
    --output-dir data/fever_rag \
    --train-samples 5000
```

**Output format**:
```
# train.source
Claim: The sun rises in the east.

# train.target
SUPPORTS
```

---

### Step 3.3: Upload FEVER Data to Modal

```bash
modal volume put rag-finetune-data \
    data/fever_rag \
    /fever_rag
```

---

### Step 3.4: Finetune on FEVER (~90 min, $1-2)

```bash
modal run extensions/modal/modal_lora_finetune.py::finetune_rag_lora \
    --data-dir /fever_rag \
    --output-dir /rag-lora-fever \
    --model-name facebook/rag-token-nq \
    --lora-rank 16 \
    --epochs 1 \
    --batch-size 4 \
    --max-target-length 20  # Labels are short
```

**Cost**: ~$0.75-1.00

---

### Step 3.5: Evaluate FEVER Classification

```bash
# Download and merge
modal volume get rag-checkpoints /rag-lora-fever ./checkpoints/rag-lora-fever
python merge_lora_checkpoint.py \
    --base-model facebook/rag-token-nq \
    --lora-checkpoint checkpoints/rag-lora-fever \
    --output-dir checkpoints/rag-token-fever-merged

# Evaluate
python eval_rag.py \
    --model_type rag_token \
    --model_name_or_path ./checkpoints/rag-token-fever-merged \
    --evaluation_set data/fever_rag/test.source \
    --gold_data_path data/fever_rag/test.target \
    --predictions_path extensions/results/fever_finetuned_predictions.txt \
    --eval_mode e2e

# Calculate classification accuracy
python calculate_fever_accuracy.py \
    --predictions extensions/results/fever_finetuned_predictions.txt \
    --gold data/fever_rag/test.target
```

**Phase 3 Deliverable**: Table 4 reproduction showing RAG classification accuracy

---

## PHASE 4: K-Value Ablation (Days 5-6)

### Goal: Novel Contribution - Optimize Retrieval Depth

**Research question**: How many documents should RAG retrieve for optimal performance?

**Method**: Test k ∈ {1, 5, 10, 20} on Natural Questions

**Why this is valuable**:
- Paper uses k=5 by default but doesn't explore alternatives
- Practical impact: More docs = slower/more expensive inference
- Finding optimal k could improve EM by 2-5%

---

### Step 4.1: Run K-Value Sweep on Modal ($3-4, parallel)

```bash
# Run all k-values in parallel (takes ~35 min total)
for k in 1 5 10 20; do
    modal run extensions/modal/modal_rag_eval.py::run_e2e \
        --model facebook/rag-token-nq \
        --dataset biencoder-nq-dev \
        --k $k &
done

# Wait for all to complete
wait

echo "K-value sweep complete!"
```

**Why these k-values?**
- k=1: Minimal retrieval baseline
- k=5: Paper's default
- k=10: Test if more helps
- k=20: Test for diminishing returns

**Cost**: 4 evaluations × ~$0.80 each = **~$3.20**

---

### Step 4.2: Download and Parse Results

```bash
# Download all k-value results
modal volume get evaluation-results /results/ ./extensions/results/k_ablation/

# Parse results
python extensions/tools/parse_k_ablation.py \
    --results-dir extensions/results/k_ablation \
    --output extensions/results/k_ablation_summary.json
```

**Expected output** (`k_ablation_summary.json`):
```json
{
  "k_values": [1, 5, 10, 20],
  "em_scores": [28.5, 33.9, 36.2, 36.5],
  "f1_scores": [38.1, 44.3, 47.8, 48.1],
  "eval_times": [15.2, 18.3, 25.1, 40.2],
  "optimal_k": 10,
  "insight": "Performance peaks at k=10 with +2.3% EM gain over k=5. k=20 adds minimal improvement (+0.3%) at 2× cost."
}
```

---

### Step 4.3: Visualize K-Value Results

```bash
# Generate k-value plot
python extensions/tools/plot_k_ablation.py \
    --data extensions/results/k_ablation_summary.json \
    --output extensions/results/k_ablation_chart.png
```

**Phase 4 Deliverable**:
- Chart showing EM/F1 vs k
- Analysis: "We find optimal k=10, improving EM by +2.3% over paper's k=5"

---

## PHASE 5: Failure Mode Analysis (Day 7, FREE)

### Goal: Deep Insight - Where Does RAG Fail?

**Research question**: Are errors due to retrieval or generation?

**Method**: Classify errors by checking if gold answer appears in retrieved docs

**Why this is valuable**:
- Identifies bottleneck (retrieval vs generation)
- Guides future improvements
- Demonstrates analytical thinking

---

### Step 5.1: Extend Evaluation to Track Failures

Create `analyze_failures.py`:

```python
#!/usr/bin/env python3
"""Analyze RAG failure modes from existing predictions."""

import json
from pathlib import Path
from typing import Dict, List

def load_predictions(pred_file: Path) -> List[str]:
    """Load predictions (one per line)."""
    return [line.strip() for line in pred_file.read_text().splitlines()]

def load_gold_answers(gold_file: Path) -> List[List[str]]:
    """Load gold answers (format: question [tab] ['ans1','ans2'])."""
    answers = []
    for line in gold_file.read_text().splitlines():
        parts = line.split('\t')
        if len(parts) >= 2:
            # Parse JSON array
            ans_list = eval(parts[1])  # Simple eval, not secure but okay for trusted data
            answers.append(ans_list)
        else:
            answers.append([])
    return answers

def load_retrieval_preds(retr_file: Path) -> List[List[str]]:
    """Load retrieved document titles (tab-separated per line)."""
    docs = []
    for line in retr_file.read_text().splitlines():
        doc_titles = line.strip().split('\t')
        docs.append(doc_titles)
    return docs

def normalize_answer(s: str) -> str:
    """Normalize answer for matching."""
    import re
    import string

    # Lower case
    s = s.lower()
    # Remove punctuation
    s = ''.join(ch if ch not in string.punctuation else ' ' for ch in s)
    # Remove articles
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    # Remove extra whitespace
    s = ' '.join(s.split())
    return s

def check_answer_in_docs(answer: str, doc_titles: List[str]) -> bool:
    """Check if answer appears in any doc title (proxy for doc content)."""
    norm_ans = normalize_answer(answer)
    for title in doc_titles:
        if norm_ans in normalize_answer(title):
            return True
    return False

def analyze_failures(
    predictions: List[str],
    gold_answers: List[List[str]],
    retrieved_docs: List[List[str]]
) -> Dict:
    """Classify failures into retrieval vs generation."""

    retrieval_failures = []
    generation_failures = []
    correct = []

    for i, (pred, golds, docs) in enumerate(zip(predictions, gold_answers, retrieved_docs)):
        # Check if prediction matches any gold answer
        is_correct = any(normalize_answer(pred) == normalize_answer(g) for g in golds)

        if is_correct:
            correct.append(i)
        else:
            # Check if any gold answer appears in retrieved docs
            has_answer_in_docs = any(check_answer_in_docs(g, docs) for g in golds)

            if has_answer_in_docs:
                # Answer was retrieved but generation failed
                generation_failures.append({
                    'index': i,
                    'prediction': pred,
                    'gold': golds,
                    'retrieved_docs': docs[:3]  # Top-3 for inspection
                })
            else:
                # Answer not retrieved
                retrieval_failures.append({
                    'index': i,
                    'prediction': pred,
                    'gold': golds,
                    'retrieved_docs': docs[:3]
                })

    total = len(predictions)
    return {
        'total_questions': total,
        'correct': len(correct),
        'retrieval_failures': len(retrieval_failures),
        'generation_failures': len(generation_failures),
        'accuracy': len(correct) / total * 100,
        'retrieval_failure_rate': len(retrieval_failures) / total * 100,
        'generation_failure_rate': len(generation_failures) / total * 100,
        'retrieval_failure_examples': retrieval_failures[:20],
        'generation_failure_examples': generation_failures[:20]
    }

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--gold', required=True)
    parser.add_argument('--retrieved', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    preds = load_predictions(Path(args.predictions))
    golds = load_gold_answers(Path(args.gold))
    docs = load_retrieval_preds(Path(args.retrieved))

    results = analyze_failures(preds, golds, docs)

    # Save to JSON
    Path(args.output).write_text(json.dumps(results, indent=2))

    # Print summary
    print(f"\n{'='*60}")
    print(f"FAILURE MODE ANALYSIS")
    print(f"{'='*60}")
    print(f"Total questions: {results['total_questions']}")
    print(f"Correct: {results['correct']} ({results['accuracy']:.1f}%)")
    print(f"Retrieval failures: {results['retrieval_failures']} ({results['retrieval_failure_rate']:.1f}%)")
    print(f"Generation failures: {results['generation_failures']} ({results['generation_failure_rate']:.1f}%)")
    print(f"{'='*60}\n")
```

---

### Step 5.2: Run Failure Analysis

```bash
# Analyze RAG-Token on NQ (using existing Phase A results)
python analyze_failures.py \
    --predictions extensions/results/phase_a/rag-token-nq_biencoder-nq-dev_e2e_predictions.txt \
    --gold extensions/local/data/dpr_data/biencoder-nq-dev.answers_qa \
    --retrieved extensions/results/phase_a/rag-token-nq_biencoder-nq-dev_retrieval_preds.tsv \
    --output extensions/results/failure_analysis_nq.json
```

**Problem**: We need retrieval predictions, which Phase A might not have saved separately.

**Solution**: Re-run retrieval-only evaluation to get retrieved docs:

```bash
# Run retrieval-only to get doc titles
modal run extensions/modal/modal_rag_eval.py::run_retrieval \
    --model facebook/rag-token-nq \
    --dataset biencoder-nq-dev \
    --k 5

# Download retrieval results
modal volume get evaluation-results \
    /results/rag-token-nq_biencoder-nq-dev_retrieval_preds.tsv \
    extensions/results/
```

**Cost**: ~$0.50 (retrieval is faster than E2E)

---

### Step 5.3: Visualize Failure Breakdown

```bash
# Create pie chart
python plot_failure_breakdown.py \
    --data extensions/results/failure_analysis_nq.json \
    --output extensions/results/failure_breakdown.png
```

**Phase 5 Deliverable**:
- Pie chart: Retrieval failures vs Generation failures
- JSON with example failures
- Analysis: "X% of errors could be fixed by better retrieval"

---

## PHASE 6: Presentation Assembly (Days 8-10)

### Use Existing `PRESENTATION_CONTENT.md`

You now have all the content needed to fill in the placeholders:

**Section 2: Reproduction**
- ✅ Phase A results (Tables 1) - already done
- ✅ Root cause analysis (RAG-Sequence bug) - from Phase 1

**Section 4: Extensions**
- ✅ Extension 1: K-value ablation (Slides 15-16) - Phase 4
- ✅ Extension 2: MS-MARCO finetuning (new slide) - Phase 2
- ✅ Extension 3: FEVER classification (new slide) - Phase 3
- ✅ Extension 4: Failure mode analysis (Slide 18) - Phase 5

---

### New Slides to Add for Phase B

Insert after Slide 14 (Extension Goals):

**Slide 14b: Extension - MS-MARCO Finetuning**

**Title**: Can RAG Adapt to New QA Domains?

**Content**:
- Reproduced Table 3 from paper
- Finetuned RAG-Token on 5K MS-MARCO samples
- Used LoRA for cost efficiency (~$1)

**Results**:
| Model | EM | F1 |
|-------|----|----|
| Pre-trained (zero-shot) | [X]% | [Y]% |
| Finetuned (1 epoch) | [X]% | [Y]% |
| **Improvement** | **+[delta]%** | **+[delta]%** |

**Insight**: LoRA finetuning with 5K samples provides [X]% improvement, demonstrating RAG's domain adaptability.

---

**Slide 14c: Extension - FEVER Classification**

**Title**: Can RAG Do Classification (Not Just Generation)?

**Content**:
- Reproduced Table 4 from paper
- Finetuned RAG to generate "SUPPORTS", "REFUTES", or "NOT ENOUGH INFO"
- 3-way classification accuracy

**Results**:
| Model | Accuracy |
|-------|----------|
| RAG-Token (finetuned) | [X]% |
| Paper (RAG-Token) | [Y]% |
| BERT baseline | [Z]% |

**Insight**: RAG achieves competitive classification performance, showing versatility beyond QA generation.

---

## Timeline Summary

| Day | Phase | Tasks | Cost | Deliverables |
|-----|-------|-------|------|--------------|
| 0 | FP16 Test | Diagnostic run | $1.50 | RAG-Sequence fix status |
| 1-2 | MS-MARCO | Download, prep, finetune, eval | $2-3 | Table 3 reproduction |
| 3-4 | FEVER | Download, prep, finetune, eval | $2-3 | Table 4 reproduction |
| 5-6 | K-value | Sweep k={1,5,10,20}, analyze | $3-4 | Optimal k chart |
| 7 | Failures | Classify errors, visualize | $0.50 | Failure breakdown |
| 8-10 | Presentation | Assemble slides, practice | $0 | 25-slide deck |

**Total**: 10 days, $9-12

---

## Cost Breakdown

| Item | Cost |
|------|------|
| FP16 diagnostic | $1.50 |
| MS-MARCO finetune + eval | $2-3 |
| FEVER finetune + eval | $2-3 |
| K-value sweep (4 runs) | $3-4 |
| Retrieval-only (failures) | $0.50 |
| **Total** | **$9-12** |

---

## Missing Scripts to Create

We need to create a few helper scripts:

1. **`prepare_fever_for_rag.py`** - Convert FEVER format to RAG format
2. **`merge_lora_checkpoint.py`** - Merge LoRA weights into base model
3. **`extensions/tools/parse_k_ablation.py`** - Parse k-value results
4. **`extensions/tools/plot_k_ablation.py`** - Visualize k-value sweep
5. **`analyze_failures.py`** - Classify failure modes (shown above)
6. **`plot_failure_breakdown.py`** - Pie chart for failures
7. **`calculate_fever_accuracy.py`** - FEVER classification metrics

Should I create these scripts now? Or do you want to start with the working FP16 command first?

---

## Next Step

**Immediate action**: Fix and re-run FP16 test:

```bash
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model facebook/rag-sequence-nq \
    --dataset biencoder-nq-dev \
    --no-use-fp16
```

Once that completes, tell me:
1. Did FP16 fix improve RAG-Sequence?
2. Should I create the missing helper scripts?
3. Ready to start Phase 2 (MS-MARCO)?

Let me know when the FP16 test finishes! 🚀
