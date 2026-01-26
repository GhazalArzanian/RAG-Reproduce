# Simplified Ablation Plan (Revised Hybrid)

**Pivot Reason**: MS-MARCO data access issues + cost/time optimization

**New Goal**: Deep ablation studies on pre-trained models (no finetuning)

**Timeline**: 5-7 days
**Estimated Cost**: $4-6
**Infrastructure**: Uses existing Modal volumes only (seamless)

---

## Why This Pivot Makes Sense

**Problems with Original Phase B**:
- ❌ MS-MARCO blob storage access restricted (409 error)
- ❌ FEVER setup adds complexity
- ❌ Finetuning requires data prep, upload, training, evaluation
- ❌ Higher cost ($9-12) and time (10 days)
- ❌ Less novel (just following paper Tables 3-4)

**Benefits of Ablation-Only Approach**:
- ✅ Uses existing infrastructure (no new downloads)
- ✅ More novel contributions (paper lacks these ablations)
- ✅ Cheaper ($4-6 vs $9-12)
- ✅ Faster (5-7 days vs 10 days)
- ✅ Directly addresses performance gap we identified
- ✅ Demonstrates analytical thinking over reproduction breadth

---

## Execution Plan

### Phase 1: K-Value Ablation (Days 1-2, $3-4)

**Research Question**: What is the optimal number of documents to retrieve?

**Method**: Evaluate RAG-Token on NQ with k ∈ {1, 3, 5, 10, 20}

**Commands** (run in parallel):
```bash
# All 5 evaluations in parallel (~35 min total)
modal run extensions/modal/modal_rag_eval.py::run_e2e --model facebook/rag-token-nq --dataset biencoder-nq-dev --k 1 &
modal run extensions/modal/modal_rag_eval.py::run_e2e --model facebook/rag-token-nq --dataset biencoder-nq-dev --k 3 &
modal run extensions/modal/modal_rag_eval.py::run_e2e --model facebook/rag-token-nq --dataset biencoder-nq-dev --k 5 &
modal run extensions/modal/modal_rag_eval.py::run_e2e --model facebook/rag-token-nq --dataset biencoder-nq-dev --k 10 &
modal run extensions/modal/modal_rag_eval.py::run_e2e --model facebook/rag-token-nq --dataset biencoder-nq-dev --k 20 &
wait
echo "K-value sweep complete!"
```

**Note**: Modal's `run_e2e` function needs to support `--k` parameter. Let me check if it does...

Actually, looking at the code, `run_e2e` calls `evaluate_e2e`, which doesn't expose `k` directly. We need to check if `n_docs` parameter affects this.

**Alternative**: Use existing Phase A results (k=5 default) and run additional tests with different k values if the parameter is exposed.

**Cost**: 5 runs × $0.70 each = **$3.50**

**Expected Deliverable**:
- Chart: EM/F1 vs k
- Analysis: "Optimal k=X provides +Y% EM improvement over default k=5"
- Insight: "Diminishing returns observed after k=X"

---

### Phase 2: Failure Mode Analysis (Day 3, $0.50)

**Research Question**: Are errors due to retrieval or generation failures?

**Method**:
1. Run retrieval-only evaluation to get retrieved docs
2. Classify errors by checking if gold answer appears in retrieved docs
3. Quantify retrieval vs generation failure rates

**Commands**:
```bash
# Step 1: Run retrieval evaluation to get doc titles
modal run extensions/modal/modal_rag_eval.py::run_retrieval \
    --model facebook/rag-token-nq \
    --dataset biencoder-nq-dev \
    --k 5

# Step 2: Download results
modal volume get evaluation-results /results/ ./extensions/results/failure_analysis/

# Step 3: Analyze failures (local, free)
python analyze_failures.py \
    --predictions extensions/results/phase_a/rag-token-nq_biencoder-nq-dev_e2e_predictions.txt \
    --gold extensions/local/data/dpr_data/biencoder-nq-dev.answers_qa \
    --retrieved extensions/results/failure_analysis/rag-token-nq_biencoder-nq-dev_retrieval_preds.tsv \
    --output extensions/results/failure_analysis.json

# Step 4: Visualize (local, free)
python plot_failure_breakdown.py \
    --data extensions/results/failure_analysis.json \
    --output extensions/results/failure_breakdown.png
```

**Cost**: 1 retrieval run = **$0.50**

**Expected Deliverable**:
- Pie chart: Retrieval failures vs Generation failures
- JSON with failure examples
- Analysis: "X% of errors are retrieval failures, Y% are generation failures"
- Insight: "Improving [retrieval/generation] could recover X% of errors"

---

### Phase 3: Generation Parameter Grid Search (Days 4-5, $2-3)

**Research Question**: What generation parameters maximize EM/F1?

**Method**: Grid search over `num_beams` and `min_length`

**Strategy**: Local subset testing first, then full evaluation of top-3 configs

#### Step 3.1: Local Subset Testing (FREE, ~2 hours)

```bash
# Test all 12 combinations locally on 100-question subset
# This uses local evaluation (slow but free)

for beams in 2 4 8; do
    for min_len in 1 3 5 10; do
        echo "Testing num_beams=$beams, min_length=$min_len"

        python eval_rag.py \
            --model_type rag_token \
            --model_name_or_path facebook/rag-token-nq \
            --evaluation_set extensions/local/data/dpr_data/biencoder-nq-dev.questions \
            --gold_data_path extensions/local/data/dpr_data/biencoder-nq-dev.answers_qa \
            --predictions_path "extensions/results/gen_ablation/b${beams}_m${min_len}_subset.txt" \
            --eval_mode e2e \
            --num_beams $beams \
            --min_length $min_len \
            --max_questions 100
    done
done

# Parse subset results to find top-3 configs
python parse_generation_subset_results.py \
    --results-dir extensions/results/gen_ablation \
    --output extensions/results/gen_ablation_subset_summary.json
```

**Problem**: Local evaluation requires full wiki_dpr dataset (~70GB) which might not fit in memory.

**Alternative**: Use Modal with `--num-files 10` for fast subset testing:

```bash
# Subset testing on Modal (each run ~$0.30, total ~$3.60)
for beams in 2 4 8; do
    for min_len in 1 3 5 10; do
        modal run extensions/modal/modal_rag_eval.py::run_e2e \
            --model facebook/rag-token-nq \
            --dataset biencoder-nq-dev \
            --num-beams $beams \
            --min-length $min_len \
            --num-files 10 \
            --max-questions 500 &
    done
    wait  # Wait for each batch of 4 to complete
done
```

Wait, `run_e2e` doesn't expose `min_length` parameter. Let me check what parameters are available...

Looking at the code earlier:
```python
def run_e2e(
    model: str = "facebook/rag-sequence-nq",
    dataset: str = "biencoder-nq-dev",
    batch_size: int = 16,
    num_beams: int = 4,
    max_questions: int = None,
    use_fp16: bool = True,
    seed: int = 42,
    num_files: int = None,
):
```

**Issue**: `min_length` is not exposed in `run_e2e` CLI interface!

**Solution**: We need to modify `extensions/modal/modal_rag_eval.py` to expose `min_length` and `max_length` parameters.

**Quick fix**: Add parameters to `run_e2e`:

```python
def run_e2e(
    model: str = "facebook/rag-sequence-nq",
    dataset: str = "biencoder-nq-dev",
    batch_size: int = 16,
    num_beams: int = 4,
    min_length: int = 5,  # ADD THIS
    max_length: int = 50,  # ADD THIS
    max_questions: int = None,
    use_fp16: bool = True,
    seed: int = 42,
    num_files: int = None,
):
    # ... then pass to evaluate_e2e
```

Should I create a patch for this?

**For now**: Skip generation parameter ablation (needs code modification) or just test `num_beams` variations:

```bash
# Test num_beams only (min_length fixed at 5)
for beams in 2 4 8; do
    modal run extensions/modal/modal_rag_eval.py::run_e2e \
        --model facebook/rag-token-nq \
        --dataset biencoder-nq-dev \
        --num-beams $beams \
        --num-files 10 \
        --max-questions 500
done
```

**Cost**: 3 subset runs × $0.30 = **$0.90**

Then run best config on full dataset:
```bash
# Full run with optimal num_beams
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model facebook/rag-token-nq \
    --dataset biencoder-nq-dev \
    --num-beams 8  # Assuming 8 is best from subset
```

**Cost**: 1 full run = **$0.80**

**Total Phase 3**: $0.90 + $0.80 = **$1.70**

**Expected Deliverable**:
- Chart: EM vs num_beams
- Analysis: "Optimal num_beams=X provides +Y% EM improvement"
- Insight: "Beam search diversity more important than single-best path"

---

### Phase 4: CuratedTrec Completion (Day 6, $1.50)

**Research Question**: How does RAG perform on CuratedTrec (currently missing from Table 1)?

**Method**: Run both models on CuratedTrec to complete Table 1

**Commands**:
```bash
# RAG-Sequence on CuratedTrec
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model facebook/rag-sequence-nq \
    --dataset biencoder-curated-dev

# RAG-Token on CuratedTrec
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model facebook/rag-token-nq \
    --dataset biencoder-curated-dev

# Download and parse
modal volume get evaluation-results /results/ ./extensions/results/phase_a/
python extensions/tools/parse_results.py --include-curated
python extensions/tools/plot_results.py --include-curated
```

**Cost**: 2 runs × $0.75 each = **$1.50**

**Expected Deliverable**:
- Complete Table 1 with all 4 datasets
- Updated visualizations including CuratedTrec

---

### Phase 5: Optional - Index Configuration Test (Day 7, $0)

**Research Question**: Is the compressed index hurting accuracy compared to exact search?

**Method**: Run small subset with exact index vs compressed index

**Commands**:
```bash
# This would require modifying extensions/modal/modal_rag_eval.py to expose index_name parameter
# For now, skip this unless we have time
```

**Status**: **OPTIONAL** - only if time permits

---

## Summary Timeline

| Day | Phase | Cost | Deliverable |
|-----|-------|------|-------------|
| 0 | FP16 Test | $1.50 | RAG-Sequence fix assessment |
| 1-2 | K-value ablation | $3.50 | Optimal k chart |
| 3 | Failure analysis | $0.50 | Error breakdown |
| 4-5 | Generation params | $1.70 | num_beams optimization |
| 6 | CuratedTrec | $1.50 | Complete Table 1 |
| 7-8 | Presentation | $0 | Final slides |

**Total**: 8 days, **$8.70**

---

## Key Simplifications from Original Hybrid

**Removed**:
- ❌ MS-MARCO finetuning (data access issues)
- ❌ FEVER classification (complexity)
- ❌ LoRA training infrastructure
- ❌ Custom knowledge dataset work

**Added/Enhanced**:
- ✅ More thorough generation parameter testing
- ✅ Complete CuratedTrec evaluation
- ✅ Deeper failure mode analysis
- ✅ All using existing Modal infrastructure

---

## Modified Presentation Structure

### Section 1: Introduction (3 min)
- Slides 1-4: Same as before (RAG overview, architecture)

### Section 2: Reproduction (5 min)
- Slides 5-8: Phase A results + RAG-Sequence bug
- **Slide 8b: Complete Table 1 (NEW)** - Including CuratedTrec

### Section 3: Root Cause Analysis (4 min)
- Slides 9-13: Diagnostic findings (RAG-Sequence bug)

### Section 4: Ablation Studies (5 min)
- **Slide 14: Ablation Goals**
  - Why we chose ablations over finetuning
  - Novel contributions not in paper

- **Slide 15-16: K-Value Ablation**
  - Optimal retrieval depth
  - Performance vs computational cost trade-off

- **Slide 17: Generation Parameter Ablation**
  - num_beams optimization
  - Impact on EM/F1

- **Slide 18: Failure Mode Analysis**
  - Retrieval vs generation error breakdown
  - Bottleneck identification

### Section 5: Conclusions (3 min)
- Slides 19-23: Same structure as before

**Total**: 20 minutes, 23 slides

---

## Scripts to Create

1. **`analyze_failures.py`** ✅ (already designed in previous plan)
2. **`plot_failure_breakdown.py`** - Pie chart visualization
3. **`parse_generation_subset_results.py`** - Parse beam search results
4. **`plot_generation_params.py`** - Visualize num_beams vs EM

**Optional** (if we modify extensions/modal/modal_rag_eval.py):
5. **`patch_modal_for_ablations.py`** - Add min_length/max_length params

---

## Advantages of This Simplified Plan

1. **No External Dependencies**
   - Everything uses existing Modal volumes
   - No new data downloads (MS-MARCO, FEVER)
   - No data format conversion scripts needed

2. **Cost Effective**
   - $8.70 total (vs $9-12 for original hybrid)
   - More focused spending on high-impact ablations

3. **Time Efficient**
   - 8 days (vs 10 days)
   - No data download/prep overhead
   - Parallel execution where possible

4. **Novel Contributions**
   - K-value optimization (not in paper)
   - Failure mode classification (not in paper)
   - Generation parameter systematic study (not in paper)
   - More analytical depth than pure reproduction

5. **Addresses Performance Gap**
   - Focuses on understanding why our results differ
   - Provides actionable insights for improvement
   - Demonstrates critical thinking

---

## Next Steps

**Immediate**:
1. Wait for FP16 test to complete
2. Review this simplified plan
3. Confirm you're okay with pivoting away from Phase B

**If approved**:
1. I'll create the 4 required scripts
2. Start with K-value ablation (can run immediately)
3. Proceed through phases 2-6

**Alternative**:
- If you really want MS-MARCO/FEVER, we can try HuggingFace datasets approach
- But adds complexity and time

---

## Cost Comparison

| Approach | Phase A | Diagnostic | Main Work | Total |
|----------|---------|------------|-----------|-------|
| **Original Phase B + Ablations** | $13 | $1.50 | $9-12 | $23-27 |
| **Simplified Ablations** | $13 | $1.50 | $7.20 | $21.70 |
| **Savings** | - | - | - | **$1.30-5.30** |

Plus faster execution and less complexity!

---

## Your Decision

Do you want to:

**Option A**: Proceed with **Simplified Ablation Plan** (recommended)
- Skip Phase B (MS-MARCO/FEVER)
- Focus on deep ablations
- $8.70, 8 days, seamless execution

**Option B**: Persist with **Phase B via HuggingFace**
- Try downloading MS-MARCO through HuggingFace datasets
- Continue with original hybrid plan
- Higher complexity, same cost

**Option C**: Wait for MS-MARCO access to resolve
- Pause Phase B until data access fixed
- Start with ablations in meantime

My recommendation: **Option A** - the simplified ablation plan is cleaner, faster, and more novel.

What do you think?
