# Local vs Modal Evaluation: Parameter Differences

This guide explains the differences between local subset evaluation and Modal full-dataset evaluation, including why parameters differ and what results to expect.

## Quick Toggle

```bash
# Local evaluation (free, subset, quick iteration)
python extensions/tools/run_eval.py --env local --eval-mode retrieval
python extensions/tools/run_eval.py --env local --eval-mode e2e

# Modal evaluation (paid, full dataset, production)
python extensions/tools/run_eval.py --env modal --eval-mode retrieval
python extensions/tools/run_eval.py --env modal --eval-mode e2e

# Dry run (see what would execute)
python extensions/tools/run_eval.py --env local --eval-mode e2e --dry-run
```

## Parameter Comparison Table

| Parameter | Local | Modal | Why Different? |
|-----------|-------|-------|----------------|
| **Dataset Size** | 1.3M passages (10/161 files) | 21M passages (full) | Local RAM constraints (16-24GB) |
| **Precision** | FP32 | FP16 | Modal has more GPU memory, FP16 saves 50% |
| **Batch Size (Retrieval)** | 8 | 16 | Modal has 64GB RAM vs local 16-24GB |
| **Batch Size (E2E)** | 4 | 8 (16 for Seq) | Generation is memory-intensive |
| **RAM Allocation** | 16-24GB | 64GB | Modal cloud resources |
| **GPU** | Optional (CUDA/CPU) | Required (L40S 48GB) | Modal provides dedicated GPU |
| **Cost** | Free | $0.50 (retrieval), $1.50 (E2E) | Cloud compute costs |
| **Runtime (Retrieval)** | 5-10 min | 15-20 min | Full dataset is larger |
| **Runtime (E2E)** | 15-20 min | 25-35 min | Full dataset + generation |
| **Cache Location** | ./extensions/local/datasets_cache | /data (Modal volume) | Different storage |
| **FAISS Index** | Built locally | Pre-built on Modal volume | Cached for speed |

## Generation Parameters (Now Identical)

After Phase A fixes, these are **identical** in both environments:

| Parameter | Value | Notes |
|-----------|-------|-------|
| `num_beams` | 4 | Beam search width |
| `min_length` | 5 | **Fixed from 1** - prevents trivial answers |
| `max_length` | 50 | Maximum answer tokens |
| `seed` | 42 | **New** - for reproducibility |
| `bad_words_ids` | *removed* | **Fixed** - was causing 1-token bug |

## Expected Performance Differences

### Retrieval Evaluation

| Metric | Local (Subset) | Modal (Full) | Explanation |
|--------|----------------|--------------|-------------|
| **P@1** | 40-45% | 50-55% | Smaller corpus = harder to find exact match |
| **P@5** | 70-75% | 85-90% | Top-5 more forgiving |
| **P@10** | 80-85% | 90-95% | Even more forgiving |

**Why lower on local?**
- Local uses only 6.2% of the full corpus (1.3M vs 21M passages)
- Fewer passages means lower chance of containing the answer
- This is expected and not a problem

### End-to-End Evaluation

| Metric | Local (Subset) | Modal (Full) | Explanation |
|--------|----------------|--------------|-------------|
| **EM** | 30-35% | 43-45% | Retrieval affects answer quality |
| **F1** | 35-40% | 50-55% | Partial matches slightly better |

**Why lower on local?**
- Generation quality should be similar (same model, same params)
- Difference is primarily due to retrieval quality
- If retrieved docs don't contain answer, generation fails
- ~10-15 point gap is expected due to corpus size

**⚠️ If local EM is <20%:**
- Check that generation fixes are applied (no bad_words_ids, min_length=5)
- Verify answers are >1 token (not empty or single token)
- Run diagnostic: check first few predictions manually

## When to Use Each Environment

### Use Local When:
- ✅ Testing code changes before Modal
- ✅ Iterating on model architecture
- ✅ Debugging generation issues
- ✅ Experimenting with hyperparameters
- ✅ Quick sanity checks (5-20 min)
- ✅ You don't have Modal credits

### Use Modal When:
- ✅ Final reproduction results for paper
- ✅ Comparing models (need fair comparison)
- ✅ Reporting performance numbers
- ✅ After validating changes locally
- ✅ Need full dataset retrieval quality

## Configuration Files

Configurations are stored in `extensions/config/*.yaml` and loaded automatically by `extensions/tools/run_eval.py`:

### `extensions/config/local.yaml`
```yaml
environment: local
dataset:
  wiki_dpr_num_files: 10  # Subset
  expected_passages: 1300000
  cache_dir: ./extensions/local/datasets_cache
model:
  use_fp16: false  # FP32 for stability
  batch_size: 8
evaluation:
  retrieval:
    k: 1
    batch_size: 8
  e2e:
    num_beams: 4
    min_length: 5  # Fixed!
    max_length: 50
    batch_size: 4
    seed: 42
expected_results:
  retrieval_p1: 40
  e2e_em: 30
```

### `extensions/config/modal.yaml`
```yaml
environment: modal
dataset:
  wiki_dpr_num_files: 161  # Full
  expected_passages: 21015324
  cache_dir: /data
model:
  use_fp16: true  # Save memory
  batch_size: 16
evaluation:
  retrieval:
    k: 1
    batch_size: 16
  e2e:
    num_beams: 4
    min_length: 5  # Fixed!
    max_length: 50
    batch_size: 8
    seed: 42
expected_results:
  retrieval_p1: 50
  e2e_em: 44
cost_estimates:
  retrieval: "$0.50 (~15-20 min)"
  e2e: "$1.50 (~25-35 min)"
```

## Numerical Precision Impact

**FP16 vs FP32 difference: ~1-2% EM**

- Local uses FP32 (more precise, slower)
- Modal uses FP16 (less precise, 2x faster, 50% less memory)
- Rounding differences affect generation probabilities slightly
- This is acceptable for research reproduction

To test FP16 locally (if GPU available):
```bash
# Add --use_fp16 flag when calling eval_rag.py directly
python eval_rag.py --use_fp16 ...
```

## Troubleshooting

### "Dataset cache not found"
```bash
# Local
./extensions/local/download/download_wiki_dpr.sh --index_name exact

# Modal
modal run extensions/modal/modal_rag_eval.py::setup_all
```

### "Modal not authenticated"
```bash
modal token new
```

### "Out of memory" (local)
- Reduce batch size in `extensions/config/local.yaml`
- Use CPU instead of GPU: `device: cpu`
- Close other applications

### "Answers are only 1 token"
- ❌ **OLD BUG**: `bad_words_ids=[[0, 0]]` caused this
- ✅ **FIXED**: Removed in Phase A
- If still happening, check that fixes are applied:
  ```bash
  grep "bad_words_ids" eval_rag.py  # Should not find it
  grep "min_length=5" eval_rag.py   # Should find it
  ```

### "Local EM much lower than expected (<20%)"
Possible causes:
1. Generation fixes not applied → Check eval_rag.py
2. Wrong gold data format → Check .answers_qa file exists
3. Model mismatch → Verify model name
4. Dataset not loaded correctly → Check cache has .arrow files

## Development Workflow

**Recommended workflow to save Modal credits:**

1. **Develop locally** - Make changes, test with subset
   ```bash
   python extensions/tools/run_eval.py --env local --eval-mode e2e
   ```

2. **Verify fixes** - Check EM >30%, answers >1 token
   ```bash
   # Look at first few predictions
   head predictions_e2e_local.txt
   ```

3. **Dry-run Modal** - Syntax check without execution
   ```bash
   python extensions/tools/run_eval.py --env modal --eval-mode e2e --dry-run
   ```

4. **Run on Modal** - Full evaluation with complete dataset
   ```bash
   python extensions/tools/run_eval.py --env modal --eval-mode e2e
   ```

5. **Compare results** - Understand differences
   ```bash
   python extensions/scripts/compare_results.py --local results_local.json --modal results_modal.json
   ```

## Cost Management

**Modal pricing (as of 2026-01):**
- CPU: ~$0.10/hr
- L40S GPU (48GB): ~$1.60/hr
- RAM: ~$0.01/GB/hr
- Storage: ~$0.15/GB/month

**Total costs:**
- Setup (one-time): ~$5 (90-120 min)
- Retrieval eval: ~$0.50 (15-20 min)
- E2E eval: ~$1.50 (25-35 min)

**Saving credits:**
1. Test locally first (free)
2. Use `--max_questions 100` for quick tests
3. Only run full evals when needed
4. Download results to avoid re-running

## Results Interpretation

### Example Results

**Local (Subset):**
```
Precision@1: 42.3%
EM: 32.1%
F1: 36.8%
```

**Modal (Full):**
```
Precision@1: 52.7%
EM: 44.2%
F1: 51.3%
```

**Analysis:**
- P@1 gap: 10.4 points - Expected due to corpus size
- EM gap: 12.1 points - Also expected, driven by retrieval
- Both meet thresholds - Local >30%, Modal >44%
- ✅ Changes validated locally before Modal!

## Summary

| Aspect | Local | Modal |
|--------|-------|-------|
| **Purpose** | Quick iteration, development | Final results, reproduction |
| **Dataset** | 6.2% subset | 100% full |
| **Speed** | 5-20 min | 15-35 min |
| **Cost** | Free | $0.50-$1.50 per run |
| **Memory** | 16-24GB | 64GB |
| **GPU** | Optional | Required (L40S) |
| **Expected EM** | 30-35% | 43-45% |
| **When to use** | Always test first | After local validation |

**Key Takeaway:** Local and Modal use different datasets (subset vs full), so expect 10-15 point lower scores locally. This is normal! The important part is that generation parameters are now **identical** after Phase A fixes.
