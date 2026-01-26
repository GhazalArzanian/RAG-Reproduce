# Modal RAG Evaluation - Cloud Execution Guide

This guide explains how to use Modal to run RAG evaluations on the full 21M-passage wiki_dpr dataset in the cloud.

## Why Modal?

**Local Limitation:** Building a FAISS index for 21M × 768-dimensional embeddings requires 40-60GB RAM. Local execution on M4 Pro (16-24GB RAM) fails with OOM errors at ~78% completion.

**Modal Solution:** Run on cloud instances with 64GB+ RAM for one-time setup, then evaluate on GPU instances. Total cost: ~$5 one-time setup + ~$1.50 per evaluation.

## Prerequisites

1. **Install Modal:**
   ```bash
   pip install modal
   ```

2. **Authenticate with Modal:**
   ```bash
   modal token new
   ```
   This will open a browser to authenticate with your Modal account (free tier available).

3. **Prepare local data files:**
   Ensure you have the DPR evaluation data in `extensions/local/data/dpr_data/`:
   ```
   extensions/local/data/dpr_data/
   ├── biencoder-nq-dev.questions       (6,515 questions)
   ├── biencoder-nq-dev.pages           (gold retrieval answers)
   └── biencoder-nq-dev.answers_qa      (gold generation answers)
   ```

## Quick Start

### 1. One-Time Setup (~90-120 minutes, $5 cost)

Run the complete setup process to download the dataset and build the FAISS index:

```bash
modal run extensions/modal/modal_rag_eval.py::setup_all
```

This will:
- Download wiki_dpr dataset (no_index config) from HuggingFace Hub (~2-3 hours, $1-2)
- Build FAISS HNSW index from 21M passages (~60-90 min, $3-5)
- Cache everything in persistent Modal volumes for reuse

**Note:** You only need to run this once. The volumes persist across runs.

### 2. Run Evaluations

#### End-to-End Evaluation (Recommended)

Evaluates both retrieval and generation (EM and F1 metrics):

```bash
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model facebook/rag-sequence-nq \
    --dataset biencoder-nq-dev
```

**Resources:** L40S GPU, 32GB RAM
**Runtime:** ~25-35 minutes for 6,515 questions
**Cost:** ~$1.50 per run

**Expected Results:**
- Exact Match: 40-45%
- F1 Score: 50-55%

#### Retrieval-Only Evaluation

Evaluates only retrieval performance (Precision@k):

```bash
modal run extensions/modal/modal_rag_eval.py::run_retrieval \
    --model facebook/rag-sequence-nq \
    --dataset biencoder-nq-dev \
    --k 1
```

**Resources:** 16GB RAM, 8 CPU cores (no GPU)
**Runtime:** ~15-20 minutes for 6,515 questions
**Cost:** ~$0.50 per run

**Expected Results:**
- Precision@1: 50-60%

### 3. Download Results

```bash
# List results
modal volume ls evaluation-results

# Download all results
modal volume get evaluation-results /results/ ./extensions/results/

# Download specific file
modal volume get evaluation-results /results/biencoder-nq-dev_e2e_predictions.txt ./predictions.txt
```

## Available Commands

### Setup Commands

```bash
# Complete setup (recommended for first time)
modal run extensions/modal/modal_rag_eval.py::setup_all

# Or run steps individually:
modal run extensions/modal/modal_rag_eval.py::setup_wiki_dpr_dataset  # Download dataset
modal run extensions/modal/modal_rag_eval.py::build_faiss_index       # Build FAISS index
```

### Evaluation Commands

```bash
# E2E evaluation (retrieval + generation)
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model facebook/rag-sequence-nq \
    --dataset biencoder-nq-dev \
    --batch-size 8 \
    --num-beams 4

# Retrieval evaluation
modal run extensions/modal/modal_rag_eval.py::run_retrieval \
    --model facebook/rag-sequence-nq \
    --dataset biencoder-nq-dev \
    --k 1 \
    --n-docs 5

# Test with subset (for debugging)
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model facebook/rag-sequence-nq \
    --dataset biencoder-nq-dev \
    --max-questions 100
```

## Command-Line Arguments

### E2E Evaluation (`run_e2e`)

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `facebook/rag-sequence-nq` | HuggingFace model name or path |
| `--dataset` | `biencoder-nq-dev` | Dataset name (must match files in `extensions/local/data/dpr_data/`) |
| `--batch-size` | `8` | Batch size for evaluation |
| `--num-beams` | `4` | Number of beams for generation |
| `--max-questions` | `None` | Limit number of questions (for testing) |

### Retrieval Evaluation (`run_retrieval`)

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `facebook/rag-sequence-nq` | HuggingFace model name or path |
| `--dataset` | `biencoder-nq-dev` | Dataset name |
| `--k` | `1` | K for Precision@k metric |
| `--n-docs` | `5` | Number of documents to retrieve |
| `--batch-size` | `8` | Batch size for evaluation |
| `--max-questions` | `None` | Limit number of questions (for testing) |

## Understanding Modal Volumes

The application uses 4 persistent volumes:

1. **`wiki-dpr-dataset`** (~70GB)
   - Contains 161 Arrow files with 21M passage embeddings (no pre-built index)
   - Populated by `setup_wiki_dpr_dataset`
   - Read-only after setup

2. **`faiss-index-cache`** (6GB)
   - Contains pre-built FAISS HNSW index
   - Populated by `build_faiss_index`
   - Read-only after build

3. **`hf-model-cache`** (~10GB)
   - HuggingFace models and tokenizers
   - Auto-populated on first use
   - Persistent across runs to avoid re-downloading

4. **`evaluation-results`**
   - Stores predictions and metrics
   - One subdirectory per evaluation run
   - Download results from here

### Managing Volumes

```bash
# List all volumes
modal volume ls

# List contents of a volume
modal volume ls wiki-dpr-dataset
modal volume ls faiss-index-cache
modal volume ls evaluation-results

# Download entire volume
modal volume get evaluation-results / ./downloaded_extensions/results/

# Delete a volume (caution: this deletes all data!)
modal volume delete evaluation-results
```

## Cost Breakdown

### One-Time Setup
- **Dataset download:** ~$1-2 (4 CPU, 8GB RAM, 2-3 hours)
- **FAISS index build:** ~$3-5 (16 CPU, 64GB RAM, 60-90 min)
- **Total:** ~$4-7 (one-time)

### Per Evaluation
- **Retrieval mode:** ~$0.50 (8 CPU, 16GB RAM, 15-20 min)
- **E2E mode (sequential):** ~$1.50 (L40S GPU, 32GB RAM, 25-35 min)
- **E2E mode (parallel 8x):** ~$2.50 (8× L40S GPUs, ~5 min)

### Monthly Usage (4 evaluations)
- **Setup:** $5-8 (month 1 only)
- **Runs:** 4 × $1.50 = $6/month
- **Total:** $11-14 first month, $6/month ongoing

## Troubleshooting

### "FAISS index not found"

Run the setup first:
```bash
modal run extensions/modal/modal_rag_eval.py::build_faiss_index
```

### "No Arrow files found"

The dataset hasn't been downloaded. Run:
```bash
modal run extensions/modal/modal_rag_eval.py::setup_wiki_dpr_dataset
```

### "ModuleNotFoundError: No module named 'modal'"

Install Modal:
```bash
pip install modal
```

### "Not authenticated with Modal"

Authenticate:
```bash
modal token new
```

### Out of memory errors

The Modal functions are configured with sufficient memory. If you still encounter OOM:
- Reduce `--batch-size` (default is 8, try 4 or 2)
- Check that you're using the correct GPU (L40S for E2E evaluation)

### Evaluation takes too long

For faster iteration during development:
- Use `--max-questions 100` to test with a subset
- Use retrieval mode (`run_retrieval`) instead of E2E mode

## Comparing with Local Execution

| Aspect | Local (M4 Pro) | Modal Cloud |
|--------|----------------|-------------|
| **Dataset size** | Limited to ~1.3M passages (subset) | Full 21M passages |
| **RAM required** | 16-24GB (fails at index build) | 64GB for setup, 16-32GB for eval |
| **Index build** | Fails with OOM at 78% | Succeeds in 60-90 min |
| **Evaluation** | ~15 min (subset only) | ~30 min (full dataset) |
| **Accuracy** | Degraded (subset) | Full accuracy |
| **Cost** | $0 (but can't run full eval) | ~$1.50 per eval |

## Advanced Usage

### Testing with Different Models

```bash
# RAG-Token model
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model facebook/rag-token-nq

# Custom fine-tuned model
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model path/to/my/finetuned/rag
```

### Parallel Evaluation (8x faster, higher cost)

To implement parallel evaluation, modify the `evaluate_e2e` function to use Modal's `.map()` for parallel processing:

```python
# Split questions into 8 chunks
chunk_size = len(questions) // 8
chunks = [questions[i:i+chunk_size] for i in range(0, len(questions), chunk_size)]

# Process in parallel
results = evaluate_e2e_chunk.map(chunks)
```

This reduces runtime from ~30 minutes to ~5 minutes, but increases cost from $1.50 to $2.50.

### Inspecting Predictions

```bash
# Download predictions
modal volume get evaluation-results /results/biencoder-nq-dev_e2e_predictions.txt ./preds.txt

# View first 10 predictions
head -10 preds.txt

# Compare with gold answers
paste extensions/local/data/dpr_data/biencoder-nq-dev.questions preds.txt | head -10
```

## Best Practices

1. **Run setup once:** The volumes persist, so you only need to run `setup_all` once.

2. **Test with subsets first:** Use `--max-questions 100` to verify everything works before running full evaluation.

3. **Use retrieval mode for development:** Cheaper and faster than E2E mode, good for quick iterations.

4. **Monitor costs:** Check your Modal dashboard regularly to track spending.

5. **Clean up old results:** Periodically clean the `evaluation-results` volume to save storage costs.

## Support

For issues or questions:
- **Modal documentation:** https://modal.com/docs
- **Modal Discord:** https://modal.com/discord
- **RAG models:** https://huggingface.co/facebook/rag-sequence-nq

## Next Steps

After running evaluations:
1. Analyze results by comparing predictions with gold answers
2. Experiment with different models (RAG-Token, fine-tuned models)
3. Tune hyperparameters (num_beams, batch_size, n_docs)
4. Build visualizations of retrieval performance
5. Implement error analysis to identify failure modes
