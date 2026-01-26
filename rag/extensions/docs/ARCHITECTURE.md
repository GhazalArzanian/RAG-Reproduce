# RAG Repository Architecture

This document provides a comprehensive overview of the RAG reproduction project structure, execution flows, and extension points.

---

## Table of Contents

1. [Repository Structure](#repository-structure)
2. [File Purposes](#file-purposes)
3. [Execution Flows](#execution-flows)
4. [Configuration System](#configuration-system)
5. [Extension Points](#extension-points)
6. [Development Workflow](#development-workflow)

---

## Repository Structure

```
rag/
├── ARCHITECTURE.md                 # This file - repository structure guide
├── CLAUDE.md                       # Project overview for AI assistants
├── README.md                       # Main project documentation
│
├── extensions/config/                         # Environment configuration files
│   ├── local.yaml                  # Local subset evaluation config
│   └── modal.yaml                  # Modal full dataset config
│
├── extensions/docs/                           # Additional documentation
│   ├── LOCAL_VS_MODAL.md          # Parameter comparison guide
│   ├── WORKFLOW_GUIDE.md          # Step-by-step execution guide
│   └── phase_a/                   # Phase A documentation
│       ├── README.md              # Phase A index
│       ├── PHASE_A_COMPLETE.md   # Consolidated fixes
│       ├── PREPARATION_CHECKLIST.md
│       └── START_PHASE_A.md
│
├── extensions/experiments/                    # Experimental and debugging code
│   └── debug/                     # Phase A diagnostic scripts (archived)
│       ├── README.md              # Diagnostic docs
│       ├── diagnostic_generation_minimal.py
│       ├── diagnostic_generation_simple.py
│       ├── diagnostic_generation_test.py
│       └── diagnostic_modal_test.py
│
├── extensions/scripts/                        # Utility and verification scripts
│   ├── verify_phase_a.sh          # Automated verification
│   ├── compare_results.py         # Results comparison tool
│   └── test_generation_fixes.sh   # Generation parameter test
│
├── extensions/local/                          # Local development helpers
│   ├── extensions/config/                    # Environment setup
│   │   └── env.sh                 # Environment variables
│   ├── setup/                     # Installation scripts
│   │   └── setup_env.sh           # Virtual environment setup
│   ├── download/                  # Dataset download scripts
│   │   ├── download_wiki_dpr.sh   # Wiki DPR dataset
│   │   └── download_dpr_eval.sh   # DPR evaluation data
│   ├── data/                      # Data preparation
│   │   ├── prepare_dpr_eval.sh    # Format conversion
│   │   ├── run_use_own_knowledge_dataset.sh
│   │   └── dpr_data/             # Prepared evaluation data
│   ├── eval/                      # Evaluation scripts
│   │   ├── run_eval_retrieval.sh
│   │   └── run_eval_subset.sh
│   ├── finetune/                  # Finetuning scripts
│   │   ├── run_finetune_rag.sh
│   │   └── run_consolidate_checkpoint.sh
│   ├── demo/                      # Quick demos
│   │   └── run_rag_demo.sh
│   ├── datasets_cache/            # Cached datasets (gitignored)
│   └── hf_cache/                  # HuggingFace cache (gitignored)
│
├── Core evaluation scripts         # Main entry points
│   ├── extensions/tools/run_eval.py                # ⭐ Unified extensions/local/Modal wrapper
│   ├── eval_rag.py                # Main evaluation script
│   ├── extensions/tools/eval_rag_subset.py         # Subset evaluation (local testing)
│   └── extensions/modal/modal_rag_eval.py          # Modal cloud evaluation
│
├── Core pipeline scripts
│   ├── finetune_rag.py            # RAG finetuning
│   ├── consolidate_rag_checkpoint.py  # Checkpoint consolidation
│   └── use_own_knowledge_dataset.py   # Custom knowledge dataset
│
└── Dependencies
    ├── requirements.txt            # Python dependencies
    └── extensions/requirements/requirements_frozen.txt     # Frozen versions
```

---

## File Purposes

### Entry Points (What You Run)

| File | Purpose | Environment | When to Use |
|------|---------|-------------|-------------|
| **`extensions/tools/run_eval.py`** | Unified evaluation wrapper | Both | **⭐ Always start here** |
| `eval_rag.py` | Main evaluation script | Local | Direct invocation if needed |
| `extensions/tools/eval_rag_subset.py` | Subset evaluation | Local | Quick local testing |
| `extensions/modal/modal_rag_eval.py` | Cloud evaluation | Modal | Full dataset evaluation |
| `finetune_rag.py` | Model finetuning | Local/Modal | Training custom models |

**Recommendation:** Use `extensions/tools/run_eval.py` for all evaluations - it handles environment detection, validation, and configuration automatically.

### Configuration Files (Parameters)

| File | Purpose | Contains |
|------|---------|----------|
| `extensions/config/local.yaml` | Local subset config | Dataset size, batch sizes, FP32 params |
| `extensions/config/modal.yaml` | Modal full config | Full dataset, batch sizes, FP16, costs |
| `extensions/local/config/env.sh` | Environment variables | Cache paths, HuggingFace config |

### Documentation (Understanding the System)

| File | Purpose | Read When |
|------|---------|-----------|
| `ARCHITECTURE.md` | This file | Understanding repository structure |
| `CLAUDE.md` | Project overview | Onboarding, AI assistant context |
| `README.md` | Main docs | Installation, basic usage |
| `extensions/docs/LOCAL_VS_MODAL.md` | Parameter comparison | Choosing local vs Modal |
| `extensions/docs/WORKFLOW_GUIDE.md` | Step-by-step guide | Running evaluations |
| `extensions/docs/phase_a/PHASE_A_COMPLETE.md` | Phase A fixes | Understanding generation fixes |

### Helper Scripts (Automation)

| Script | Purpose | Usage |
|--------|---------|-------|
| `extensions/local/setup/setup_env.sh` | Create virtual environment | One-time setup |
| `extensions/local/download/download_wiki_dpr.sh` | Download Wikipedia corpus | Dataset setup |
| `extensions/local/download/download_dpr_eval.sh` | Download evaluation data | Eval setup |
| `extensions/local/data/prepare_dpr_eval.sh` | Format conversion | Eval data prep |
| `extensions/local/eval/run_eval_retrieval.sh` | Retrieval evaluation | Testing retrieval |
| `extensions/local/eval/run_eval_subset.sh` | Quick subset eval | Fast iteration |
| `extensions/scripts/verify_phase_a.sh` | Verify all fixes | Testing setup |
| `extensions/scripts/compare_results.py` | Compare local vs Modal | Results analysis |

### Internal Modules (Don't Run Directly)

| File | Purpose | Used By |
|------|---------|---------|
| `consolidate_rag_checkpoint.py` | Merge checkpoint components | Finetuning workflow |
| `use_own_knowledge_dataset.py` | Create custom knowledge dataset | Custom data pipeline |

---

## Execution Flows

### Flow 1: Local Subset Evaluation (Development)

**Purpose:** Quick iteration, debugging, testing changes before Modal

```
┌─────────────────────────────────────────────────────────────┐
│                    Local Subset Evaluation                  │
└─────────────────────────────────────────────────────────────┘

User runs:
  python extensions/tools/run_eval.py --env local --eval-mode e2e
                     │
                     ├─> Loads extensions/config/local.yaml
                     │   • wiki_dpr_num_files: 10 (1.3M passages)
                     │   • batch_size: 4
                     │   • use_fp16: false
                     │   • expected_em: 30
                     │
                     ├─> Validates environment
                     │   ✓ Dataset cache exists (./extensions/local/datasets_cache)
                     │   ✓ Python 3.11
                     │   ✓ datasets==3.6.0
                     │
                     ├─> Shows cost estimate
                     │   "Free (~15-20 min)"
                     │
                     └─> Builds command:
                         python extensions/tools/eval_rag_subset.py \
                           --eval_mode e2e \
                           --eval_batch_size 4 \
                           --min_length 5 \
                           --seed 42
                                │
                                ├─> Loads wiki_dpr subset (10/161 files)
                                │   • Uses extensions/local/datasets_cache
                                │   • ~1.3M passages loaded
                                │
                                ├─> Loads model facebook/rag-sequence-nq
                                │   • FP32 precision
                                │   • CPU or CUDA if available
                                │
                                ├─> Loads DPR eval data
                                │   • extensions/local/data/dpr_data/biencoder-nq-dev.questions
                                │   • extensions/local/data/dpr_data/biencoder-nq-dev.answers_qa
                                │
                                ├─> Builds FAISS index (if not cached)
                                │   • 1.3M vectors, 768-dim
                                │   • HNSW index
                                │   • ~5-10 min one-time cost
                                │
                                ├─> Evaluates (batch_size=4)
                                │   For each batch:
                                │     1. Retrieve top-5 docs
                                │     2. Generate answer
                                │        • num_beams=4
                                │        • min_length=5 (fixed!)
                                │        • max_length=50
                                │        • seed=42
                                │     3. Compute EM/F1
                                │
                                └─> Saves results
                                    • predictions_e2e_local.txt
                                    • Metrics: EM ~30-35%

Expected time: 15-20 minutes
Expected EM: 30-35% (lower than Modal due to smaller corpus)
Cost: Free
```

### Flow 2: Modal Full Dataset Evaluation (Production)

**Purpose:** Final results, paper reproduction, complete dataset

```
┌─────────────────────────────────────────────────────────────┐
│                 Modal Full Dataset Evaluation               │
└─────────────────────────────────────────────────────────────┘

User runs:
  python extensions/tools/run_eval.py --env modal --eval-mode e2e
                     │
                     ├─> Loads extensions/config/modal.yaml
                     │   • wiki_dpr_num_files: 161 (21M passages)
                     │   • batch_size: 8
                     │   • use_fp16: true
                     │   • expected_em: 44
                     │
                     ├─> Validates environment
                     │   ✓ Modal installed
                     │   ✓ Modal authenticated (modal token current)
                     │
                     ├─> Shows cost estimate
                     │   "~$1.50 (~25-35 min)"
                     │
                     └─> Builds command:
                         modal run extensions/modal/modal_rag_eval.py::run_e2e \
                           --model facebook/rag-sequence-nq \
                           --dataset biencoder-nq-dev \
                           --batch-size 8 \
                           --use-fp16 true \
                           --seed 42
                                │
                                │ (Modal cloud execution starts)
                                │
                                ├─> Mounts Modal volumes
                                │   • wiki-dpr-dataset (~70GB)
                                │   • faiss-index-cache (6GB)
                                │   • hf-model-cache (~10GB)
                                │   • evaluation-results (results)
                                │
                                ├─> Loads cached wiki_dpr (full, 21M)
                                │   ⚡ Uses prepare_concatenated_dataset cache
                                │   • 1-2 seconds (vs 12-18 min uncached)
                                │   • 21,015,324 passages validated
                                │
                                ├─> Loads FAISS index (cached)
                                │   ⚡ Validates existing index
                                │   • 21M vectors, HNSW
                                │   • Skip rebuild (saves $3-5)
                                │
                                ├─> Loads model (FP16)
                                │   • facebook/rag-sequence-nq
                                │   • torch.float16
                                │   • L40S GPU (48GB)
                                │
                                ├─> Downloads DPR eval data
                                │   • biencoder-nq-dev.questions
                                │   • biencoder-nq-dev.answers_qa
                                │   • SHA-256 verification
                                │
                                ├─> Evaluates (batch_size=8, FP16)
                                │   For each batch:
                                │     1. Retrieve top-5 docs (from 21M)
                                │     2. Generate answer
                                │        • num_beams=4
                                │        • min_length=5 (fixed!)
                                │        • max_length=50
                                │        • seed=42
                                │        • FP16 precision
                                │     3. Compute EM/F1
                                │     4. Every 10 batches: gc.collect()
                                │
                                ├─> Debug logging (first batch)
                                │   • Shows retrieved docs
                                │   • Shows generated answer
                                │   • Validates pipeline
                                │
                                └─> Saves structured results
                                    /results/20260123_143022_rag-sequence-nq_biencoder-nq-dev_e2e/
                                      ├─ predictions.txt
                                      ├─ metrics.json
                                      └─ summary.txt

                                    Metrics: EM ~43-45%

Expected time: 25-35 minutes
Expected EM: 43-45% (matches paper)
Cost: ~$1.50
```

### Flow 3: Setup Workflow (One-Time)

**Local Setup:**
```
1. Create environment
   └─> ./extensions/local/setup/setup_env.sh
       ├─ Creates venv with Python 3.11
       ├─ Installs requirements.txt
       └─ Validates datasets==3.6.0

2. Set environment variables
   └─> source ./extensions/local/config/env.sh
       ├─ HF_HOME=./extensions/local/hf_cache
       ├─ HF_DATASETS_CACHE=./extensions/local/datasets_cache
       └─ OpenMP/MPS settings

3. Download wiki_dpr subset
   └─> ./extensions/local/download/download_wiki_dpr.sh --index_name exact
       ├─ Downloads 10/161 Arrow files (~6GB)
       ├─ Saves to ./extensions/local/datasets_cache
       └─ ~10-15 min download

4. Download DPR evaluation data
   └─> ./extensions/local/download/download_dpr_eval.sh --name biencoder-nq-dev
       ├─ Downloads questions, gold answers
       └─ Saves to ./extensions/local/data/dpr_data/

5. Prepare evaluation data
   └─> ./extensions/local/data/prepare_dpr_eval.sh --name biencoder-nq-dev
       ├─ Converts to .questions, .answers_qa format
       └─ Ready for eval_rag.py

6. Verify setup
   └─> ./extensions/scripts/verify_phase_a.sh
       ✓ All checks pass
```

**Modal Setup:**
```
1. Install Modal
   └─> pip install modal

2. Authenticate
   └─> modal token new
       (Opens browser for auth)

3. Setup all (one-time, ~90-120 min, ~$5)
   └─> modal run extensions/modal/modal_rag_eval.py::setup_all
       ├─ Step 1: Download wiki_dpr full (161 files, ~70GB)
       │   → wiki-dpr-dataset volume
       ├─ Step 2: Build FAISS index (21M vectors, 40-60 min)
       │   → faiss-index-cache volume
       ├─ Step 3: Cache concatenated dataset (15-20 min)
       │   → wiki-dpr-dataset volume
       └─ Step 4: Download DPR eval data
           → evaluation-results volume

4. Verify volumes
   └─> modal volume ls
       ✓ wiki-dpr-dataset
       ✓ faiss-index-cache
       ✓ hf-model-cache
       ✓ evaluation-results
```

---

## Configuration System

### How Configs Work

```python
# extensions/tools/run_eval.py loads environment-specific configuration

def load_config(env):
    """Load config from extensions/config/{env}.yaml"""
    config_path = Path(f"extensions/config/{env}.yaml")
    with open(config_path) as f:
        return yaml.safe_load(f)

# Config structure:
config = {
    'environment': 'local',  # or 'modal'
    'dataset': {
        'wiki_dpr_num_files': 10,  # Subset size
        'expected_passages': 1300000,
        'cache_dir': './extensions/local/datasets_cache'
    },
    'model': {
        'use_fp16': False,  # Precision
        'batch_size': 8
    },
    'evaluation': {
        'e2e': {
            'num_beams': 4,
            'min_length': 5,  # Fixed from 1
            'max_length': 50,
            'batch_size': 4,
            'seed': 42
        }
    },
    'expected_results': {
        'retrieval_p1': 40,
        'e2e_em': 30
    }
}
```

### Parameter Inheritance

```
extensions/config/local.yaml
       │
       └─> extensions/tools/run_eval.py
              │
              ├─> Builds command for extensions/tools/eval_rag_subset.py
              │   • Passes batch_size, min_length, seed
              │   • Uses cache_dir for dataset
              │
              └─> Validates results against expected_results
```

### Adding New Parameters

1. Add to `extensions/config/local.yaml` and `extensions/config/modal.yaml`:
   ```yaml
   evaluation:
     e2e:
       my_new_param: value
   ```

2. Update `extensions/tools/run_eval.py` to read and pass parameter:
   ```python
   my_param = config['evaluation']['e2e'].get('my_new_param', default)
   cmd.extend(["--my_new_param", str(my_param)])
   ```

3. Add argument to target script (`eval_rag.py` or `extensions/modal/modal_rag_eval.py`):
   ```python
   parser.add_argument("--my_new_param", default=default, type=int)
   ```

---

## Extension Points

### Adding New Evaluation Datasets

**1. Download dataset:**
```bash
./extensions/local/download/download_dpr_eval.sh --name my-new-dataset
```

**2. Prepare dataset:**
```bash
./extensions/local/data/prepare_dpr_eval.sh --name my-new-dataset
```

**3. Update configs (if needed):**
```yaml
# extensions/config/local.yaml
evaluation:
  datasets:
    - biencoder-nq-dev
    - my-new-dataset  # Add here
```

**4. Run evaluation:**
```bash
python extensions/tools/run_eval.py --env local --eval-mode e2e --dataset my-new-dataset
```

### Adding New RAG Models

**1. Add model to evaluation:**
```bash
python extensions/tools/run_eval.py \
    --env local \
    --eval-mode e2e \
    --model facebook/my-new-rag-model
```

**2. If model needs special handling:**

Edit `extensions/modal/modal_rag_eval.py:infer_model_type()`:
```python
def infer_model_type(model_name_or_path: str) -> str:
    if "my-special-model" in model_name_or_path.lower():
        return "my_custom_type"
    # ... existing logic
```

Edit `extensions/modal/modal_rag_eval.py` model loading:
```python
if model_type == "my_custom_type":
    model = MyCustomRagModel.from_pretrained(...)
    # Special configuration
```

### Adding Custom Knowledge Datasets

**1. Prepare CSV:**
```
title\ttext
Document 1\tContent of document 1
Document 2\tContent of document 2
```

**2. Create knowledge dataset:**
```bash
CSV_PATH=/path/to/my_data.tsv \
OUTPUT_DIR=/path/to/my_knowledge_dataset \
./extensions/local/data/run_use_own_knowledge_dataset.sh
```

**3. Use in evaluation:**
```bash
python eval_rag.py \
    --model_name_or_path my_custom_rag_model \
    --index_name custom \
    --passages_path /path/to/my_knowledge_dataset \
    ...
```

### Adding New Evaluation Metrics

**1. Define metric function in `eval_rag.py`:**
```python
def compute_custom_metric(predictions, gold_answers):
    """Compute custom metric."""
    scores = []
    for pred, gold in zip(predictions, gold_answers):
        score = my_custom_logic(pred, gold)
        scores.append(score)
    return sum(scores) / len(scores)
```

**2. Add to evaluation loop:**
```python
# After EM and F1 computation
custom_score = compute_custom_metric(predictions, gold_answers)
print(f"Custom Metric: {custom_score:.2f}%")
```

**3. Save to metrics:**
```python
metrics = {
    "em": em,
    "f1": f1,
    "custom_metric": custom_score
}
```

---

## Development Workflow

### Recommended Workflow

```
1. Make code changes
   └─ Edit eval_rag.py, extensions/modal/modal_rag_eval.py, etc.

2. Verify locally first
   └─ python extensions/tools/run_eval.py --env local --eval-mode e2e --dry-run
      ✓ Check command syntax

3. Test with small subset
   └─ python extensions/tools/run_eval.py --env local --eval-mode e2e
      ✓ Verify EM > 30%
      ✓ Check answers > 1 token
      ✓ ~15-20 min, free

4. Compare with baseline (if available)
   └─ python extensions/scripts/compare_results.py --local new.json --modal baseline.json

5. Dry-run Modal
   └─ python extensions/tools/run_eval.py --env modal --eval-mode e2e --dry-run
      ✓ Check Modal command syntax

6. Run on Modal
   └─ python extensions/tools/run_eval.py --env modal --eval-mode e2e
      ✓ Full dataset evaluation
      ✓ ~25-35 min, ~$1.50

7. Download and analyze results
   └─ modal volume get evaluation-results /results/ ./extensions/results/

8. Commit changes
   └─ git add .
   └─ git commit -m "Descriptive message"
```

### Testing Strategy

**Unit tests:** None currently (manual testing)

**Integration tests:**
- `extensions/scripts/verify_phase_a.sh` - Automated verification
- `extensions/scripts/test_generation_fixes.sh` - Generation parameter test
- Manual: Run local evaluation, check EM > 30%

**End-to-end tests:**
- Run full Phase A (6 evaluations)
- Compare metrics with expected results
- Validate answer quality manually

### Git Workflow

```
main branch
    │
    ├─ Features developed directly (small project)
    │
    ├─ Before committing:
    │  • Run ./extensions/scripts/verify_phase_a.sh
    │  • Test local evaluation
    │  • Check answers are coherent
    │
    └─ Commit with descriptive messages
       • "Fix generation parameters (remove bad_words_ids, min_length=5)"
       • "Add Modal caching optimizations"
       • "Create unified extensions/tools/run_eval.py wrapper"
```

---

## Component Dependencies

```
┌─────────────────────────────────────────────────────────┐
│                     User Entry Point                    │
│                     extensions/tools/run_eval.py                         │
└────────────────┬──────────────────────┬─────────────────┘
                 │                      │
         ┌───────▼────────┐     ┌──────▼──────┐
         │  extensions/config/*.yaml │     │  env check  │
         └───────┬────────┘     └──────┬──────┘
                 │                      │
         ┌───────▼──────────────────────▼───────┐
         │     Command Builder                   │
         │  • Loads parameters from config       │
         │  • Validates environment              │
         │  • Builds execution command           │
         └───────┬──────────────────────┬────────┘
                 │                      │
        ┌────────▼────────┐    ┌───────▼──────────┐
        │ eval_rag.py     │    │ extensions/modal/modal_rag_eval.py│
        │ (local)         │    │ (Modal cloud)    │
        └────────┬────────┘    └───────┬──────────┘
                 │                      │
         ┌───────▼──────────────────────▼───────┐
         │     Shared Dependencies               │
         │  • HuggingFace transformers           │
         │  • datasets library                   │
         │  • FAISS                              │
         │  • PyTorch                            │
         └───────────────────────────────────────┘
```

### Critical Dependencies

| Dependency | Version | Purpose | Notes |
|------------|---------|---------|-------|
| Python | 3.11 | Runtime | Required for datasets<4.0 |
| datasets | 3.6.0 | wiki_dpr loading | Pinned for compatibility |
| transformers | Latest | RAG models | HuggingFace transformers |
| faiss-cpu | Latest | Vector search | Use faiss-gpu if CUDA available |
| torch | Latest | Deep learning | CPU or CUDA |
| modal | Latest | Cloud execution | Modal cloud only |
| pyyaml | Latest | Config loading | For extensions/tools/run_eval.py |

---

## Performance Characteristics

### Local Subset

| Operation | Time | Memory | Notes |
|-----------|------|--------|-------|
| Dataset loading | 30-60s | 2-3GB | 10/161 Arrow files |
| FAISS index build | 5-10 min | 3-4GB | One-time, cached |
| FAISS index load | 10-20s | 2GB | From cache |
| Retrieval eval (3610 Q) | 5-10 min | 4-6GB | batch_size=8 |
| E2E eval (3610 Q) | 15-20 min | 6-8GB | batch_size=4, FP32 |

**Total RAM needed:** 16GB minimum, 24GB recommended

### Modal Full

| Operation | Time | Cost | Notes |
|-----------|------|------|-------|
| Dataset loading (cached) | 1-2s | ~$0.01 | Concatenated cache |
| Dataset loading (uncached) | 12-18 min | ~$0.60 | From 161 Arrow files |
| FAISS index load | 10-20s | ~$0.05 | Pre-built, cached |
| FAISS index build | 40-60 min | ~$3-5 | Avoid with caching |
| Retrieval eval (3610 Q) | 15-20 min | ~$0.50 | batch_size=16 |
| E2E eval (3610 Q) | 25-35 min | ~$1.50 | batch_size=8, FP16 |

**Modal resources:** L40S GPU (48GB), 64GB RAM, 4 vCPUs

---

## Summary

### Key Takeaways

1. **Always use `extensions/tools/run_eval.py`** - Simplifies local vs Modal execution
2. **Test locally first** - Free, quick validation before Modal
3. **Configs are YAML** - Easy to understand and modify
4. **Phase A fixes are critical** - Especially generation parameters
5. **Modal is cached** - Setup once, fast evaluations thereafter

### Quick Reference

```bash
# Verify setup
./extensions/scripts/verify_phase_a.sh

# Local evaluation (development)
python extensions/tools/run_eval.py --env local --eval-mode e2e

# Modal evaluation (production)
python extensions/tools/run_eval.py --env modal --eval-mode e2e

# Compare results
python extensions/scripts/compare_results.py --local local.json --modal modal.json
```

### Further Reading

- **Parameter differences:** `extensions/docs/LOCAL_VS_MODAL.md`
- **Step-by-step guide:** `extensions/docs/WORKFLOW_GUIDE.md`
- **Phase A fixes:** `extensions/docs/phase_a/PHASE_A_COMPLETE.md`
- **Project overview:** `CLAUDE.md`, `README.md`
