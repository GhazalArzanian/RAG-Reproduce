# Hugging Face Fallback for DPR Datasets

## Problem

Some DPR evaluation datasets return **HTTP 403 Forbidden** errors when downloading from Facebook's servers:
- `biencoder-webq-dev` ❌ (403 error)
- `biencoder-curated-dev` ❌ (403 error)

## Solution

Automatic fallback to Hugging Face datasets when original downloads fail.

## What Works

### ✅ Available on Hugging Face

| DPR Dataset | HuggingFace Dataset | Status |
|-------------|---------------------|--------|
| `biencoder-nq-dev` | `nq_open` | ✅ Works |
| `biencoder-trivia-dev` | `trivia_qa` (rc.nocontext) | ✅ Works |
| `biencoder-webq-dev` | `web_questions` | ✅ Works (uses test split) |

### ❌ Not Available

| DPR Dataset | Status |
|-------------|--------|
| `biencoder-curated-dev` | ❌ No HF equivalent |

## How It Works

### Local Downloads (Automatic)

When you run `./extensions/tools/run_phase_a.sh`, the download script automatically:

1. **Tries original DPR download** from Facebook servers
2. **If 403 error:** Falls back to Hugging Face
3. **Converts format:** HF → DPR JSON format
4. **Continues normally**

No manual intervention needed!

### Modal Downloads

You can download directly on Modal:

```bash
# Download all 3 available datasets on Modal
modal run extensions/modal/modal_rag_eval.py::download_from_huggingface --dataset all

# Or download individual datasets
modal run extensions/modal/modal_rag_eval.py::download_from_huggingface --dataset webq
modal run extensions/modal/modal_rag_eval.py::download_from_huggingface --dataset nq
modal run extensions/modal/modal_rag_eval.py::download_from_huggingface --dataset trivia
```

### Manual Local Download

If you want to download locally using HF directly:

```bash
python extensions/local/download/download_from_huggingface.py --dataset all
# Or specific: --dataset webq, --dataset nq, --dataset trivia
```

## Important Limitation

**Hugging Face datasets lack `positive_ctxs` (gold retrieval contexts)**

This means:
- ✅ **End-to-end (E2E) evaluation WORKS** - Questions + answers are sufficient
- ❌ **Retrieval-only evaluation FAILS** - Needs gold document contexts

For this reproduction, we're doing E2E evaluation, so **this is fine**!

## Workaround for CuratedTrec

Since CuratedTrec is not available on Hugging Face, you have two options:

### Option 1: Skip CuratedTrec (Recommended)

Run with only 3 datasets (6 evaluations instead of 8):

```bash
# Edit extensions/tools/run_phase_a.sh line 35 to:
DATASETS=("biencoder-nq-dev" "biencoder-trivia-dev" "biencoder-webq-dev")

# Then run normally
./extensions/tools/run_phase_a.sh
```

This gives you:
- ✅ 6 evaluations (3 datasets × 2 models)
- ✅ ~75% of Table 1 reproduced
- ✅ Cost: ~$9-12 instead of ~$12-15

### Option 2: Manual Download Attempts

Try downloading CuratedTrec with different methods:

```bash
# Method 1: With user agent
curl -L -H "User-Agent: Mozilla/5.0" \
  -o extensions/local/data/dpr_data/biencoder-curated-dev.json.gz \
  https://dl.fbaipublicfiles.com/dpr/data/retriever/biencoder-curated-dev.json.gz

# Method 2: Via wget
wget --user-agent="Mozilla/5.0" \
  https://dl.fbaipublicfiles.com/dpr/data/retriever/biencoder-curated-dev.json.gz \
  -O extensions/local/data/dpr_data/biencoder-curated-dev.json.gz

# Method 3: Check if available elsewhere
# (May need to search for alternative sources)
```

## Implementation Details

### Files Modified

1. **`extensions/local/download/download_from_huggingface.py`** (NEW)
   - Downloads from HuggingFace
   - Converts to DPR format

2. **`extensions/local/download/download_dpr_eval.sh`** (MODIFIED)
   - Added automatic fallback logic
   - Detects 403 errors and switches to HF

3. **`extensions/modal/modal_rag_eval.py`** (MODIFIED)
   - Added `download_from_huggingface()` function
   - Allows direct download on Modal

### Data Format Conversion

HuggingFace format:
```json
{
  "question": "what does jamaican people speak?",
  "answers": ["Jamaican Creole", "Jamaican English"]
}
```

DPR format:
```json
{
  "dataset": "webq_dev_hf",
  "question": "what does jamaican people speak?",
  "answers": ["Jamaican Creole", "Jamaican English"],
  "positive_ctxs": [],
  "negative_ctxs": [],
  "hard_negative_ctxs": []
}
```

The empty context arrays don't affect E2E evaluation.

## Testing

Test the fallback system:

```bash
# Test WebQuestions download (will use HF fallback)
./extensions/local/download/download_dpr_eval.sh --name biencoder-webq-dev

# Verify conversion
ls -lh extensions/local/data/dpr_data/biencoder-webq-dev.*

# Should see:
#   biencoder-webq-dev.json
#   biencoder-webq-dev.questions
#   biencoder-webq-dev.pages
#   biencoder-webq-dev.answers_qa
```

## Summary

**Current Status:**
- ✅ NQ: Works (original or HF)
- ✅ TriviaQA: Works (original or HF)
- ✅ WebQuestions: Works (HF fallback)
- ❌ CuratedTrec: Not available on HF

**Recommendation:**
Run Phase A with 3 datasets for complete automatic workflow.

**Expected Table 1 Coverage:**
```
| Dataset       | RAG-Token | RAG-Sequence |
|---------------|-----------|--------------|
| NQ            | ✅        | ✅           |
| TriviaQA      | ✅        | ✅           |
| WebQuestions  | ✅        | ✅           |
| CuratedTrec   | ❌        | ❌           |
```

75% coverage is still excellent for reproduction!
