# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository reproduces the RAG (Retrieval-Augmented Generation) paper for a university research project. RAG combines a pre-trained seq2seq model (BART) with a retrieval mechanism (DPR) to access relevant Wikipedia passages during generation.

**Paper:** https://arxiv.org/abs/2005.11401

**⚠️ IMPORTANT METHODOLOGY UPDATE (2026-01-24):**
- **Index Configuration**: Now using `psgs_w100.nq.compressed` (pre-built FAISS index)
- **Matches Paper**: IVF+PQ compression, 36GB memory (not manual HNSW build)
- **Benefits**: Eliminates 60-90 min build step, saves $3-5, matches Transformers default
- **See**: `PAPER_ALIGNMENT.md` and `METHODOLOGY_CHANGES.md` for details

**Key constraint:** Due to resource-intensive operations (21M Wikipedia passages with FAISS index), the project uses Modal (modal.com) for cloud execution instead of local runs.

## Repository Structure

- **`rag/`** - Main RAG implementation (fixed question encoder, trainable generator)
  - Core scripts: `finetune_rag.py`, `eval_rag.py`, `consolidate_rag_checkpoint.py`, `use_own_knowledge_dataset.py`
  - `modal_rag_eval.py` - Modal cloud execution script for evaluations
  - `local/` - Helper scripts organized by function (setup, download, eval, finetune, demo)

- **`rag-end2end-retriever/`** - Extended implementation enabling end-to-end training including the DPR context encoder

## Environment Setup

### Prerequisites

**Python version:** 3.11 (required because `datasets<4.0.0` doesn't support Python 3.13)

### Local Development Setup

```bash
# 1. Create virtual environment
cd rag/
./local/setup/setup_env.sh

# 2. Activate environment
source ./local/venv/bin/activate

# 3. Environment variables (set before running any scripts)
source ./local/config/env.sh
# Or manually:
export HF_HOME="$PWD/local/hf_cache"
export HF_DATASETS_CACHE="$PWD/local/datasets_cache"
```

**Important:** The `local/config/env.sh` script automatically selects cache directories (prefers populated local caches, falls back to `~/.cache/huggingface`) and sets OpenMP/MPS flags to prevent crashes on macOS.

### Modal Cloud Setup

Modal is used for resource-intensive operations (index building, full evaluations):

```bash
pip install modal
modal token new  # Authenticate (free tier available)
```

## Common Commands

### Modal Evaluation (Recommended for Full Dataset)

**One-time setup (~90-120 min, $5):**
```bash
modal run rag/modal_rag_eval.py::setup_all
```

**Run end-to-end evaluation (~25-35 min, ~$1.50):**
```bash
modal run rag/modal_rag_eval.py::run_e2e \
    --model facebook/rag-sequence-nq \
    --dataset biencoder-nq-dev
```

**Run retrieval-only evaluation (~15-20 min, ~$0.50):**
```bash
modal run rag/modal_rag_eval.py::run_retrieval \
    --model facebook/rag-sequence-nq \
    --dataset biencoder-nq-dev \
    --k 1
```

**Download results:**
```bash
modal volume ls evaluation-results
modal volume get evaluation-results /results/ ./results/
```

### Local Evaluation Scripts

**Quick demo (uses dummy dataset, no large downloads):**
```bash
./local/demo/run_rag_demo.sh
```

**Prepare DPR evaluation data:**
```bash
./local/download/download_dpr_eval.sh --name biencoder-nq-dev
./local/data/prepare_dpr_eval.sh --name biencoder-nq-dev
```

**Run retrieval evaluation (local):**
```bash
./local/eval/run_eval_retrieval.sh
```

**Run subset evaluation (for testing without full dataset):**
```bash
./local/eval/run_eval_subset.sh
```

### Finetuning

**Basic finetuning:**
```bash
DATA_DIR=/path/to/data OUTPUT_DIR=/path/to/out ./local/finetune/run_finetune_rag.sh
```

Data format required (6 files in `$DATA_DIR`):
```
train.source, train.target
val.source, val.target
test.source, test.target
```

**Consolidate custom checkpoint:**
```bash
MODEL_TYPE=rag_sequence \
DEST=/path/to/checkpoint \
GENERATOR_NAME_OR_PATH=facebook/bart-large-cnn \
QUESTION_ENCODER_NAME_OR_PATH=facebook/dpr-question_encoder-single-nq-base \
./local/finetune/run_consolidate_checkpoint.sh
```

**Create custom knowledge dataset:**
```bash
CSV_PATH=/path/to/my_csv.tsv \
OUTPUT_DIR=/path/to/my_knowledge_dataset \
./local/data/run_use_own_knowledge_dataset.sh
```

CSV format: tab-separated with "title" and "text" columns.

## Architecture

### RAG Components

1. **Question Encoder (DPR)** - `facebook/dpr-question_encoder-single-nq-base`
   - BERT-based, encodes queries into dense vectors
   - Used for MIPS (Maximum Inner Product Search) against document index

2. **Document Index** - Wikipedia December 2018 dump
   - 21M passages (100-word chunks)
   - 768-dimensional embeddings stored in FAISS HNSW index
   - Retrieved via `datasets` library (`wiki_dpr` dataset)

3. **Generator (BART)** - `facebook/bart-large` (400M parameters)
   - Seq2seq model that conditions on retrieved documents + input
   - Generates answers by marginalizing over top-k documents

### Two RAG Variants

- **RAG-Sequence** - Uses same retrieved documents for entire output sequence
- **RAG-Token** - Can use different documents per output token

### Distributed Retrieval

Two implementations for multi-GPU training:
- **PyTorch** (`--distributed_retriever pytorch`) - Worker 0 loads index, uses gather/scatter
- **Ray** (`--distributed_retriever ray`) - Separate processes load index, better for GPU loading

## Critical Implementation Details

### Dataset Compatibility

**Must use `datasets<4.0.0`** to avoid "Dataset scripts are no longer supported" error with `wiki_dpr`.

### OpenMP/Threading Configuration

All local scripts set these to prevent crashes on macOS:
```bash
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

### Cache Path Resolution

Scripts follow this priority:
1. Command-line arguments
2. Environment variables
3. Non-empty local cache directories (`local/datasets_cache`, `local/hf_cache`)
4. Global cache (`~/.cache/huggingface`)
5. Default fallback

### Modal Volumes

Modal uses 4 persistent volumes:
- `wiki-dpr-dataset` (~70GB) - 21M passage embeddings
- `faiss-index-cache` (6GB) - Pre-built FAISS HNSW index
- `hf-model-cache` (~10GB) - Models and tokenizers
- `evaluation-results` - Predictions and metrics

## Evaluation Modes

### 1. Retrieval Evaluation (`eval_mode=retrieval`)

Measures Precision@k of retrieved documents.

**Gold data format:** Tab-separated document titles per line
```
Does He Love You	Does He Love You	Red Sandy Spika dress...
```

**Available datasets:** `biencoder-nq-{train,dev,test}`, `biencoder-trivia-{train,dev}`, `biencoder-webq-{train,dev}`, `biencoder-curated-{train,dev}`

### 2. End-to-End Evaluation (`eval_mode=e2e`)

Measures generation quality (EM and F1 scores).

**Gold data formats:**
- `qa` mode: `question [tab] ['answer1','answer2',...]`
- `ans` mode: One answer per line

## Known Issues & Workarounds

1. **Local RAM limitations:** M4 Pro (16-24GB) cannot build full FAISS index - use Modal instead
2. **faiss-cpu on Apple Silicon:** If pip install fails, use `conda install -c conda-forge faiss-cpu`
3. **pytorch-lightning version:** README mentions 1.3.1 (security vulnerability), but requirements.txt allows 1.5.10-1.6.0
4. **Python 3.13 incompatibility:** Use Python 3.11 for `datasets<4.0.0`

## Default Configurations

From `local/config/env.sh`:
- `DPR_DATA_DIR`: `local/data/dpr_data`
- `DPR_DATASET_NAME`: `biencoder-nq-dev`
- `HF_DATASETS_TRUST_REMOTE_CODE`: `1`
- `TOKENIZERS_PARALLELISM`: `false`

## File Naming Conventions

DPR evaluation data files:
- `.questions` - Input queries (one per line)
- `.pages` - Gold retrieval answers (tab-separated doc titles)
- `.answers_qa` - Gold generation answers (QA format)

Predictions:
- `*_retrieval_preds.tsv` - Retrieval predictions
- `*_e2e_predictions.txt` - End-to-end predictions

## Development Workflow

1. **Test with subset first:** Use `--max-questions 100` or `./local/eval/run_eval_subset.sh`
2. **Use retrieval mode for iteration:** Faster and cheaper than E2E
3. **Full evaluations on Modal:** Ensures reproducible results with complete dataset
4. **Download results for analysis:** `modal volume get evaluation-results`

## Expected Results (facebook/rag-sequence-nq)

Based on the paper:
- **NQ E2E:** EM ~44.5%, F1 ~50-55%
- **Retrieval P@1:** ~50-60% (top-1 document contains answer)
- **Retrieval P@10:** ~90% (answer in top-10 documents)
