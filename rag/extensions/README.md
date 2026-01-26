# Extensions

This directory contains additions made during the reproduction and evaluation work.
The upstream Hugging Face RAG files remain at the repository root. Use this
folder for all local tooling, docs, datasets, and evaluation results.

## Structure
- docs/           Project documentation and reports
- tools/          Phase A runners, eval wrappers, parsers, plotting, uploads
- scripts/        Helper scripts for setup and checks
- config/         Local/Modal configuration
- modal/          Modal evaluation and finetuning
- local/          Local workflows (download, eval, finetune)
- data/           MS-MARCO subsets and other evaluation data
- results/        Evaluation outputs and plots
- experiments/    Experiments and diagnostics
- setup/          Setup helpers (bash/ps1)
- requirements/   Additional dependency pins
- test_artifacts/ Temporary test inputs

## Quick Links
- Docs index: extensions/docs/README.md
- Phase A runner: extensions/tools/run_phase_a.sh
- Phase A launcher: extensions/tools/EXECUTE_PHASE_A.sh
