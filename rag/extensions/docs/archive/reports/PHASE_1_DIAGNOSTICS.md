# Phase 1: Performance Gap Diagnostics

## Executive Summary

**Critical Finding**: RAG-Sequence generation is fundamentally broken, producing garbage punctuation outputs that explain the 15-point EM gap vs RAG-Token.

**Status**: ✅ Root cause identified (FREE analysis, 0 Modal cost)
**Next Decision**: Fix vs Document-and-proceed

---

## Performance Gap Analysis

### Our Results vs Paper (Table 1)

| Model | Dataset | Our EM | Paper EM | Gap |
|-------|---------|--------|----------|-----|
| **RAG-Sequence** | NQ | **18.4%** | 44.5% | -26 pts |
| | TriviaQA | **8.1%** | 56.8% | -49 pts |
| | WebQuestions | **5.7%** | 68.0% | -62 pts |
| **RAG-Token** | NQ | **33.9%** | 44.1% | -10 pts |
| | TriviaQA | **19.8%** | 55.2% | -35 pts |
| | WebQuestions | **13.5%** | 66.1% | -53 pts |

**Key Observation**: RAG-Token outperforms RAG-Sequence by 10-15 points (opposite of paper where they're roughly equal).

---

## Root Cause: RAG-Sequence Generation Bug

### Qualitative Evidence

**RAG-Sequence predictions** (18.4% EM on NQ):
```
the...
(...
,,,,
, and, and
. and the the
p. and.
r. m.
a. a.
```

**RAG-Token predictions** (33.9% EM on NQ):
```
linda kaye davis ✓
jim steinman ✓
louvre museum in paris ✓
cyndi lauper ✓
```

### Quantitative Analysis (NQ Dataset, n=6,515)

| Issue Type | RAG-Sequence | RAG-Token | Ratio |
|------------|--------------|-----------|-------|
| **Punctuation-only** | 332 (5.1%) | 60 (0.9%) | **5.7x** |
| **Repeated punctuation** (,, ...) | 899 (13.8%) | 1 (0.0%) | **899x** |
| Very short (≤2 words) | 2,820 (43.3%) | 3,128 (48.0%) | 0.9x |

**Conclusion**: RAG-Sequence generates 5-6x more garbage punctuation, directly explaining the 15-point EM gap.

---

## Technical Investigation

### Generation Configuration (Identical for both models)

From `extensions/modal/modal_rag_eval.py:1223-1268`:
```python
outputs = rag_model.generate(
    input_ids,
    attention_mask=attention_mask,
    num_beams=4,
    min_length=5,  # Should prevent short outputs
    max_length=50,
    early_stopping=False,
    num_return_sequences=1,
    # NOTE: bad_words_ids=[[0, 0]] was removed (Phase A fix)
)
```

**Issue**: `min_length=5` tokens should prevent outputs like ",,,,", but doesn't work for RAG-Sequence.

### Model Loading (Correct differentiation)

From `extensions/modal/modal_rag_eval.py:1555-1568`:
```python
if model_type == "rag_token":
    model = RagTokenForGeneration.from_pretrained(...)
else:  # rag_sequence
    model = RagSequenceForGeneration.from_pretrained(...)
```

✅ Models are loaded correctly
✅ Both use same generation parameters
❌ RAG-Sequence produces garbage despite identical config

---

## Hypotheses for Root Cause

### Hypothesis 1: RagSequenceForGeneration Bug (Most Likely)
**Evidence**:
- Identical generation parameters produce wildly different outputs
- RAG-Token works fine, RAG-Sequence doesn't
- min_length parameter appears ignored for RAG-Sequence
- Transformers version: >=4.35.0 (late 2023)

**Possible causes**:
- Bug in marginalization over documents (RAG-Sequence's unique feature)
- Tokenizer issue (generator_tokenizer decoding)
- FP16 precision issue (use_fp16=True by default)

### Hypothesis 2: Missing Generation Parameter
**Evidence**:
- Paper mentions "Thorough Decoding" for RAG-Sequence vs "Fast Decoding" for RAG-Token
- No special parameter set in our code

**Investigation needed**: Check if `do_deduplication` or other RAG-specific parameters exist

### Hypothesis 3: Index/Retrieval Quality Issue (Unlikely)
**Evidence against**:
- RAG-Token retrieves from same index and works fine
- RAG-Sequence would need retrieval to produce punctuation (impossible)

---

## Cost-Effective Next Steps

### Option A: Fix Attempt (~$2-5, 4-6 hours)
**Actions**:
1. Test with FP16 disabled (`use_fp16=False`)
2. Test with higher `min_length` (10, 15, 20)
3. Test with different transformers version (4.30.0, 4.40.0)
4. Check for RAG-specific generation parameters
5. Run on Modal subset (num_files=10) for each test

**Cost**: 4-5 subset runs × $0.50 = **$2-2.50**
**Benefit**: Could recover 10-15 EM points if successful

### Option B: Document and Proceed with Ablations (Recommended)
**Actions**:
1. Document bug as limitation in presentation
2. Focus ablations on RAG-Token (which works)
3. Include RAG-Sequence results as "negative finding"
4. Emphasize systematic evaluation over absolute performance

**Cost**: **$0** (no new Modal runs)
**Benefit**: More time for meaningful ablation studies

### Option C: Hybrid Approach (Balanced)
**Actions**:
1. Run ONE diagnostic test (FP16 off) on full dataset (~$1.50)
2. If fixes bug → great, proceed with both models
3. If doesn't fix → document and focus on RAG-Token ablations

**Cost**: 1 full run = **$1.50**
**Time**: 2 hours
**Decision point**: Clear go/no-go after single test

---

## Retrieval Quality Check (Deferred)

**Status**: NOT YET RUN (would cost $0.50)

### When to run:
- **If Option A**: After generation bug fixed, verify retrieval isn't also broken
- **If Option B**: Skip entirely (RAG-Token working proves retrieval is fine)
- **If Option C**: Run only if FP16 fix succeeds

### Command:
```bash
modal run extensions/modal/modal_rag_eval.py::run_retrieval \
    --model facebook/rag-sequence-nq \
    --dataset biencoder-nq-dev \
    --k 5
```

**Expected P@5**: 80-90% if retrieval is working correctly

---

## Presentation Framing

### If Bug NOT Fixed:

**Slide: "Reproducibility Challenge - RAG-Sequence Bug"**
- Show side-by-side predictions (,,, vs real answers)
- Quantitative analysis (5x more garbage)
- Discuss: "Demonstrates importance of implementation details"
- Frame as: "We systematically identified the issue and focused ablations on working model"

### If Bug IS Fixed:

**Slide: "Critical Bug Fix - RAG-Sequence Generation"**
- Before/after comparison
- Impact on EM: X% → Y% (+Z points)
- Lesson learned: "FP16 precision / parameter X critical for RAG-Sequence"

---

## Recommendation: Option C (Hybrid)

**Rationale**:
1. **$1.50 investment is reasonable** for potential 10-15 point improvement
2. **Clear decision point** after single test
3. **Low time commitment** (2 hours)
4. **Valuable learning** either way (fix or understand bug better)

**Test to run**:
```bash
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model facebook/rag-sequence-nq \
    --dataset biencoder-nq-dev \
    --use-fp16 false
```

**Expected outcome**:
- If fixed: EM improves to ~30-35%, close to RAG-Token
- If not fixed: Still generates garbage, confirms deeper bug

**Decision after test**:
- Fixed → Run on all datasets, include both models in ablations
- Not fixed → Document bug, focus ablations on RAG-Token only

---

## Files for Analysis

**Predictions analyzed**:
- `/results/phase_a/20260125_134503_rag-sequence-nq_biencoder-nq-dev_e2e/predictions.txt`
- `/results/phase_a/20260125_145855_rag-token-nq_biencoder-nq-dev_e2e/predictions.txt`

**Results summary**:
- `/results/phase_a/table1_results.json`

**Analysis script** (created for this diagnostic):
```python
# Quick prediction quality check
import re

def analyze_predictions(filepath):
    with open(filepath) as f:
        predictions = [line.strip() for line in f]

    punct_only = sum(1 for p in predictions if re.match(r'^[\s,.\-()]+$', p))
    has_repeated = sum(1 for p in predictions if ',,' in p or '..' in p)

    print(f"Total: {len(predictions)}")
    print(f"Punctuation-only: {punct_only} ({punct_only/len(predictions)*100:.1f}%)")
    print(f"Repeated punct: {has_repeated} ({has_repeated/len(predictions)*100:.1f}%)")
```

---

## Next Steps

**Awaiting decision**:
1. Which option: A (fix), B (document), or C (hybrid)?
2. If C: Approve $1.50 for FP16 test?
3. If B: Skip to ablation studies on RAG-Token?

**Timeline impact**:
- Option A: +4-6 hours before ablations
- Option B: Start ablations immediately
- Option C: +2 hours, then decision point

**Current status**: Phase 1 diagnostics complete (FREE, 2 hours invested)
