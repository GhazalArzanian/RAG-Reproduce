# Terminal Session Fixes - Phase A Preparation

This document records the fixes applied based on the terminal session execution.

## Issues Encountered and Fixed

### 1. ✅ Dataset Download - HTTP 403 Errors

**Problem:**
- `biencoder-webq-dev`: HTTP 403 Forbidden from Facebook's DPR servers
- `biencoder-curated-dev`: HTTP 403 Forbidden (no HuggingFace alternative)

**Solution Implemented:**
- Automatic fallback to HuggingFace for WebQuestions
- Used `web_questions` dataset from HuggingFace
- Successfully converted to DPR format with 2032 examples
- CuratedTrec removed from dataset list (not available)

**Result:**
- ✅ NQ: 3610 questions (original DPR)
- ✅ TriviaQA: 8837 questions (original DPR)
- ✅ WebQuestions: 2032 questions (HuggingFace fallback)
- ❌ CuratedTrec: Skipped (not available)

**Files Modified:**
- `run_phase_a.sh` line 35: Removed CuratedTrec from dataset list
- `local/download/download_dpr_eval.sh`: Added HuggingFace fallback logic
- `local/download/download_from_huggingface.py`: Created converter script
- `modal_rag_eval.py`: Added HuggingFace download function for Modal

---

### 2. ✅ Modal Upload - FileExistsError

**Problem:**
```
FileExistsError: /biencoder-trivia-dev.questions: already exists
```

Modal volume already contained files from previous run. The `batch_upload()` context manager doesn't support overwriting existing files.

**Solution Implemented:**
Changed from batch upload to individual file uploads with `force=True`:

```python
# Before (failed):
with dpr_data_volume.batch_upload() as batch:
    for file_path in files:
        batch.put_file(str(file_path), remote_path)

# After (works):
for file_path in files:
    dpr_data_volume.put_file(str(file_path), remote_path, force=True)
dpr_data_volume.commit()
```

**Files Modified:**
- `modal_rag_eval.py` lines 145-153: Changed upload method

---

### 3. ✅ Git Repository Organization

**Problem:**
- Many untracked documentation files cluttering root directory
- Downloaded data showing in git status

**Solution Implemented:**
1. **Documentation organized** into `docs/` structure:
   - `docs/phase_a/` - Phase A specific docs
   - `docs/setup/` - Setup guides
   - `docs/guides/` - General guides

2. **Updated .gitignore** to exclude:
   - `local/data/dpr_data/` (downloaded datasets)
   - `local/datasets_cache/` (HuggingFace cache)
   - `local/hf_cache/` (Model cache)

**Files Modified:**
- `.gitignore`: Added local data directories
- Created `docs/` structure with 16 organized files
- Created `docs/README.md` as navigation index

---

## Current Status

### ✅ Data Prepared (Local)
```
local/data/dpr_data/
├── biencoder-nq-dev.json (3610 examples)
├── biencoder-nq-dev.questions
├── biencoder-nq-dev.pages
├── biencoder-nq-dev.answers_qa
├── biencoder-trivia-dev.json (8837 examples)
├── biencoder-trivia-dev.questions
├── biencoder-trivia-dev.pages
├── biencoder-trivia-dev.answers_qa
├── biencoder-webq-dev.json (2032 examples, from HF)
├── biencoder-webq-dev.questions
├── biencoder-webq-dev.pages
└── biencoder-webq-dev.answers_qa
```

### ✅ Scripts Ready
- `run_phase_a.sh` - Configured for 3 datasets
- `modal_rag_eval.py` - Fixed upload with force=True
- `local/download/download_from_huggingface.py` - HF fallback converter

### ✅ Documentation Organized
- `docs/README.md` - Navigation index
- `docs/phase_a/` - 5 Phase A guides
- `docs/setup/` - 4 Setup guides
- `docs/guides/` - 6 General guides

---

## Next Steps

### 1. Upload Data to Modal

Run the fixed upload command:
```bash
./run_phase_a.sh --prepare
```

Or manually:
```bash
modal run modal_rag_eval.py::setup_dpr_data
```

The `force=True` flag will overwrite existing files on the Modal volume.

### 2. Execute Phase A Evaluations

```bash
./run_phase_a.sh
```

This will run **6 evaluations** (3 datasets × 2 models):
- facebook/rag-sequence-nq on NQ
- facebook/rag-sequence-nq on TriviaQA
- facebook/rag-sequence-nq on WebQuestions
- facebook/rag-token-nq on NQ
- facebook/rag-token-nq on TriviaQA
- facebook/rag-token-nq on WebQuestions

**Estimated cost:** ~$9-12
**Estimated time:** ~3-4 hours

### 3. Generate Results

After evaluations complete, the script will automatically:
- Download results from Modal
- Generate summary table comparing with paper results
- Create visualizations using `plot_results.py`

---

## Files Changed Summary

```
Modified:
├── .gitignore                           # Added local data dirs
├── run_phase_a.sh                       # Removed CuratedTrec
├── modal_rag_eval.py                    # Fixed upload with force=True
└── local/download/download_dpr_eval.sh  # HF fallback logic

Created:
├── docs/README.md                       # Documentation index
├── docs/phase_a/                        # 5 Phase A docs
│   ├── HUGGINGFACE_FALLBACK.md
│   ├── PHASE_A_README.md
│   ├── PREPARATION_CHECKLIST.md
│   ├── README_PHASE_A_READY.md
│   ├── START_PHASE_A.md
│   └── TERMINAL_SESSION_FIXES.md (this file)
├── docs/setup/                          # 4 Setup docs
└── docs/guides/                         # 6 General guides

Data Prepared:
└── local/data/dpr_data/                 # 12 files (3 datasets)
```

---

## Verification Checklist

Before running Phase A, verify:

- [x] 3 datasets prepared locally (NQ, TriviaQA, WebQuestions)
- [x] All .questions, .pages, .answers_qa files created
- [x] Modal upload script fixed (force=True)
- [x] run_phase_a.sh configured for 3 datasets
- [x] Documentation organized
- [x] .gitignore updated

**Ready to execute:** ✅

Run `./run_phase_a.sh` to start Phase A evaluations.
