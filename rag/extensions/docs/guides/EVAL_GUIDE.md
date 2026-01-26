# RAG Evaluation Guide

This guide shows how to run evaluations with the data you already have.

## Prerequisites ✅

All data is already downloaded and ready:
- DPR evaluation data: `extensions/local/data/dpr_data/`
- Pre-trained models: cached in `extensions/local/hf_cache/`
- Wiki DPR index: cached in `extensions/local/datasets_cache/`

## Quick Start

### 1. Retrieval Evaluation (Precision@k)

Tests how well the model retrieves relevant documents:

```bash
./extensions/local/eval/run_eval_retrieval.sh
```

**What it does:**
- Uses `biencoder-nq-dev` dataset (6,515 questions)
- Evaluates retrieval precision@1
- Uses pre-trained `facebook/rag-sequence-nq` model

**Customize:**
```bash
# Use a different dataset
DPR_DATASET_NAME=biencoder-trivia-dev ./extensions/local/eval/run_eval_retrieval.sh

# Evaluate precision@5 instead of precision@1
K=5 ./extensions/local/eval/run_eval_retrieval.sh

# Use a different model
MODEL_NAME_OR_PATH=facebook/rag-token-nq ./extensions/local/eval/run_eval_retrieval.sh
```

### 2. End-to-End Evaluation (EM & F1)

Tests the full question-answering pipeline:

```bash
./extensions/local/eval/run_eval_e2e.sh
```

**What it does:**
- Uses `biencoder-nq-dev` dataset (6,515 questions)
- Generates answers and computes Exact Match (EM) and F1 scores
- Uses pre-trained `facebook/rag-sequence-nq` model

**Customize:**
```bash
# Use 'ans' format instead of 'qa'
GOLD_DATA_MODE=ans ./extensions/local/eval/run_eval_e2e.sh

# Use a different dataset
DPR_DATASET_NAME=biencoder-trivia-dev ./extensions/local/eval/run_eval_e2e.sh

# Print predictions as they're generated
PRINT_PREDICTIONS=1 ./extensions/local/eval/run_eval_e2e.sh

# Force recalculation (ignore cached predictions)
RECALCULATE=1 ./extensions/local/eval/run_eval_e2e.sh
```

## Available Datasets

You have 4 datasets ready to use:
- `biencoder-nq-dev` (6,515 questions) - Natural Questions
- `biencoder-nq-train` (58,880 questions) - Natural Questions
- `biencoder-trivia-dev` (8,837 questions) - TriviaQA
- `biencoder-trivia-train` (78,785 questions) - TriviaQA

## Creating Answer Files for New Datasets

If you download additional DPR datasets, create answer files:

```bash
# For biencoder-nq-train
DPR_DATASET_NAME=biencoder-nq-train ./extensions/local/data/create_answer_files.sh

# For biencoder-trivia-dev
DPR_DATASET_NAME=biencoder-trivia-dev ./extensions/local/data/create_answer_files.sh
```

## Answer File Formats

### QA Format (default)
```
question [TAB] ['answer1', 'answer2', ...]
```
Example:
```
who sings does he love me with reba	['Linda Davis']
```

### ANS Format
```
answer
```
Example:
```
Linda Davis
```

## Scripts Created

### New Scripts Added to This Repo:
1. **`extensions/tools/parse_dpr_answers.py`** - Extracts answers from DPR JSON files
2. **`extensions/local/data/create_answer_files.sh`** - Wrapper to create answer files
3. **`EVAL_GUIDE.md`** - This guide

### Fixed Scripts:
1. **`extensions/local/eval/run_eval_e2e.sh`** - Now uses answer files by default
2. **`extensions/local/eval/run_eval_retrieval.sh`** - Fixed EXTRA_ARGS expansion

## Expected Output

### Retrieval Evaluation:
```
Precision@1: XX.XX
```

### End-to-End Evaluation:
```
F1: XX.XX
EM: XX.XX
```

## Troubleshooting

**Missing answer files?**
```bash
./extensions/local/data/create_answer_files.sh
```

**Want to use a different model?**
```bash
MODEL_NAME_OR_PATH=path/to/your/model ./extensions/local/eval/run_eval_retrieval.sh
```

**Need to force recalculation?**
```bash
RECALCULATE=1 ./extensions/local/eval/run_eval_e2e.sh
```
