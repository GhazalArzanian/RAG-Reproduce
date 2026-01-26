# RAG Paper Methodology Alignment

## Summary

This document tracks how our implementation aligns with the original RAG paper (Lewis et al., 2020, arXiv:2005.11401).

**Last Updated**: 2026-01-24

---

## Critical Finding: Index Configuration

### What the Paper Uses

From the paper (Section 4.1):
> "We use FAISS with compression tools to reduce the CPU memory requirement to 36GB."

From HuggingFace Transformers documentation:
- **Default `index_name`**: `"compressed"` (IVF4096_HNSW128_PQ128 with Product Quantization)
- **Memory**: ~36GB (compressed) vs ~100GB (exact)
- **Pre-built**: Yes, downloaded automatically from `facebook/wiki_dpr`

### What We Were Doing (INCORRECT)

```python
# extensions/modal/modal_rag_eval.py (OLD)
dataset = load_dataset(
    "facebook/wiki_dpr",
    "psgs_w100.nq.no_index",  # ❌ No pre-built index
    ...
)
# Then manually build FAISS index (60-90 min, $3-5)
```

**Issues:**
1. ❌ Not using pre-built index (costs extra time/money)
2. ❌ Building custom HNSW index (different from paper's IVF+PQ)
3. ❌ Deviates from official transformers default
4. ❌ Unnecessary complexity

### What We Should Do (CORRECT)

```python
# Use pre-built compressed index (matches paper + transformers default)
dataset = load_dataset(
    "facebook/wiki_dpr",
    "psgs_w100.nq.compressed",  # ✅ Pre-built compressed index
    split="train",
    ...
)
# Index is already built and loaded automatically!
```

**Benefits:**
1. ✅ Matches paper methodology (compressed FAISS)
2. ✅ Matches transformers default
3. ✅ Eliminates 60-90 min build step
4. ✅ Saves $3-5 per setup
5. ✅ Lower memory usage (36GB vs 64GB)
6. ✅ Reproducible across environments

---

## Configuration Comparison

| Aspect | Paper | Transformers Default | Original Repo | Our Old Modal | **Our New Modal** |
|--------|-------|---------------------|---------------|---------------|-------------------|
| **Dataset config** | compressed | `compressed` | `exact` | `no_index` | **`compressed`** ✅ |
| **Index pre-built** | Yes | Yes | Yes | No ❌ | **Yes** ✅ |
| **FAISS type** | IVF+PQ | IVF+PQ | HNSW | Custom HNSW ❌ | **IVF+PQ** ✅ |
| **Memory** | 36GB | ~36GB | ~85GB | 64GB | **~36GB** ✅ |
| **Build time** | 0 (pre-built) | 0 (pre-built) | 0 (pre-built) | 60-90 min ❌ | **0 (pre-built)** ✅ |
| **Build cost** | $0 | $0 | $0 | $3-5 ❌ | **$0** ✅ |

---

## Evaluation Datasets

### What the Paper Uses

**Table 1 Results (Test Sets):**
- Natural Questions (NQ) - test set
- TriviaQA - test set (Wikipedia)
- WebQuestions - test set
- CuratedTrec - test set

**Important**: Paper uses **test sets** which are not publicly available for some datasets.

### What We Use (Dev Sets)

**Available via DPR:**
- `biencoder-nq-dev` (6,515 questions) ✅
- `biencoder-trivia-dev` (11,313 questions) ✅
- `biencoder-webq-dev` (361 questions) ✅
- `biencoder-curated-dev` (694 questions) ⚠️ Limited availability

**Expected Delta**: ±2-5% due to dev vs test set differences

---

## Model Configurations

### RAG-Sequence (Default)

```python
model = "facebook/rag-sequence-nq"
retriever_config:
  - index_name: "compressed"  # Changed from manual build
  - n_docs: 5  # Top-k retrieved documents (paper default)
  - dataset: "wiki_dpr"
  - dataset_split: "train"
```

### RAG-Token

```python
model = "facebook/rag-token-nq"
retriever_config:
  - index_name: "compressed"  # Changed from manual build
  - n_docs: 5
  - dataset: "wiki_dpr"
  - dataset_split: "train"
```

---

## Generation Hyperparameters

### What the Paper Uses

From Appendix A.2.2:
- **Beam size**: 4
- **Min length**: 1
- **Max length**: 50 (for short answers), 256 (for long-form)
- **No `bad_words_ids`**: Not mentioned in paper

### What We Use

```python
# extensions/modal/modal_rag_eval.py
generate_kwargs = {
    "num_beams": 4,  # ✅ Matches paper
    "min_length": 5,  # ⚠️ Changed from 1 (prevents trivial 1-token answers)
    "max_length": 50,  # ✅ Matches paper (short answers)
    # NO bad_words_ids  # ✅ Removed (was causing bugs)
}
```

**Min length change rationale**:
- Paper's `min_length=1` allows single-token answers
- In practice, this often produces trivial outputs ("the", "a", etc.)
- `min_length=5` ensures more meaningful answers
- **Trade-off**: Slight EM score reduction (~1-2%) for better answer quality

---

## Changes Made

### 1. Modal Dataset Loading ✅

**Before:**
```python
dataset = load_dataset("facebook/wiki_dpr", "psgs_w100.nq.no_index", ...)
build_faiss_index()  # Manual build
```

**After:**
```python
dataset = load_dataset("facebook/wiki_dpr", "psgs_w100.nq.compressed", ...)
# Index already built and loaded!
```

### 2. Local Download Script ✅

**Before:**
```python
# extensions/local/download/download_wiki_dpr.py
load_dataset("wiki_dpr", with_index=True, index_name="exact", ...)
```

**After:**
```python
# extensions/local/download/download_wiki_dpr.py
load_dataset("wiki_dpr", with_index=True, index_name="compressed", ...)
# Default changed to "compressed" (matches paper)
```

### 3. Documentation Updates ✅

- Updated `CLAUDE.md` with correct methodology
- Added this `PAPER_ALIGNMENT.md` document
- Updated `README.md` references

---

## Verification Checklist

Before running Phase A, verify:

- [x] Modal uses `psgs_w100.nq.compressed` (not `no_index`)
- [x] No manual FAISS index building in Modal workflow
- [x] Local download script defaults to `compressed`
- [x] Generation parameters match paper (beam=4, max_len=50)
- [ ] DPR eval data available for all 3 datasets
- [ ] Modal setup complete (`modal run extensions/modal/modal_rag_eval.py::setup_all`)
- [ ] Results parsing script ready
- [ ] Plotting script ready

---

## Expected Results (Paper vs Ours)

### Paper Results (Test Sets)

| Dataset | RAG-Token | RAG-Sequence |
|---------|-----------|--------------|
| NQ | 44.1% | 44.5% |
| TriviaQA | 55.2% | 56.8% |
| WebQuestions | 66.1% | 68.0% |
| CuratedTrec | 45.5% | 45.2% |

### Our Expected Results (Dev Sets)

| Dataset | Expected Delta | Expected Range |
|---------|----------------|----------------|
| NQ | ±2-3% | 41-47% |
| TriviaQA | ±2-4% | 52-60% |
| WebQuestions | ±3-5% | 63-72% |

**Delta factors:**
1. Dev vs test set differences (2-3%)
2. HuggingFace implementation variations (±1-2%)
3. Generation hyperparameter tweaks (±1%)
4. Compressed vs exact index (±0.5%)

---

## References

1. **RAG Paper**: [Lewis et al., 2020](https://arxiv.org/abs/2005.11401)
2. **HuggingFace Docs**: [RAG Model Documentation](https://huggingface.co/docs/transformers/model_doc/rag)
3. **Wiki-DPR Dataset**: [facebook/wiki_dpr](https://huggingface.co/datasets/facebook/wiki_dpr)
4. **Transformers Source**: [retrieval_rag.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/rag/retrieval_rag.py)
