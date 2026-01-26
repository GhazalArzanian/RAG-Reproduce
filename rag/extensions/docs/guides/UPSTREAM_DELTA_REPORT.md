# Upstream Delta Report (RAG)

**Date**: 2026-01-26
**Upstream**: https://github.com/huggingface/transformers-research-projects/tree/main/rag
**Upstream commit**: `362a490dc36e91359fe76a7a707dc29e663196b2`

## Scope
Comparison is between `rag/` in this repo and the upstream `rag/` directory. The diff excludes local data, caches, and generated outputs (`extensions/data/`, `extensions/local/`, `extensions/results/`, `venv/`, `__pycache__/`) plus local-only extensions/docs/aux folders (`extensions/docs/`, `extensions/config/`, `extensions/scripts/`, `extensions/experiments/`).

## Summary of Local Changes
This repo extends the upstream RAG project with:
- Phase A execution and validation scripts (local + Modal orchestration)
- Modal evaluation and LoRA finetuning workflows
- Additional evaluation scripts and result plotting
- Dataset preparation and upload utilities
- Extensive documentation and architecture notes

## Modified Files (from upstream)
- `rag/eval_rag.py`
  - Removed `bad_words_ids` to avoid 1-token generation bug.
  - Default `min_length` increased to 5.
  - Added `--seed` for reproducibility.
  - Added `--use_fp16` and FP16 inference support.
  - Added guard for empty predictions in scoring.
- `rag/requirements.txt`
  - Pinned `datasets==3.6.0`.
  - Added `peft>=0.7.0`.

## Local-Only Files (not in upstream)
### Execution and Setup
- `extensions/tools/EXECUTE_PHASE_A.sh`
- `extensions/tools/run_phase_a.sh`
- `extensions/tools/run_phase_a.bat`
- `extensions/tools/run_eval.py`
- `extensions/setup/setup.sh`
- `extensions/setup/setup.ps1`
- `extensions/setup/setup_remote.sh`
- `extensions/setup/setup_remote.bat`

### Modal and Finetuning
- `extensions/modal/modal_rag_eval.py`
- `extensions/modal/modal_lora_finetune.py`

### Evaluation, Reporting, and Ablations
- `extensions/tools/parse_results.py`
- `extensions/tools/plot_results.py`
- `extensions/tools/parse_k_ablation.py`
- `extensions/tools/plot_k_ablation.py`
- `extensions/tools/run_k_ablation.sh`
- `extensions/tools/eval_rag_manual_dataset.py`
- `extensions/tools/eval_rag_subset.py`
- `extensions/tools/eval_rag_test_subset.py`

### Dataset Utilities
- `extensions/tools/download_msmarco_hf.py`
- `extensions/tools/prepare_msmarco_subset.py`
- `extensions/tools/split_msmarco_data.py`
- `extensions/tools/upload_dpr_data.py`
- `extensions/tools/upload_dpr_subset.py`
- `extensions/tools/parse_dpr_answers.py`

### Verification and Diagnostics
- `extensions/tools/verify_optimizations.sh`
- `extensions/tools/verify_phase_a_data.py`
- `extensions/tools/add_k_parameter_patch.py`

### Local Test Artifacts
- `extensions/test_artifacts/test_gold_tmp.txt`
- `extensions/test_artifacts/test_questions_tmp.txt`
- `extensions/tools/test_wiki_dpr_loading.py`

### Additional Dependency Lists
- `extensions/requirements/requirements_frozen.txt`
- `extensions/requirements/requirements_remote.txt`

### Documentation and Structure (directories)
- `extensions/docs/`
- `extensions/config/`
- `extensions/scripts/`
- `extensions/experiments/`
- `extensions/local/`
- `extensions/data/`
- `extensions/results/`

## Notes
- The local tree contains Phase A artifacts and workflow documentation that are intentionally absent from upstream.
- If you want a full line-by-line diff for any specific file, call it out and I can generate it.
