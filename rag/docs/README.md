# RAG Reproduction - Documentation

Complete documentation for reproducing the RAG paper (Lewis et al., NeurIPS 2020).

## 📁 Documentation Structure

### Phase A: Open-Domain QA Evaluation
Located in `phase_a/`

- **[START_PHASE_A.md](phase_a/START_PHASE_A.md)** - Quick start guide for Phase A
- **[PHASE_A_README.md](phase_a/PHASE_A_README.md)** - Complete Phase A documentation
- **[PREPARATION_CHECKLIST.md](phase_a/PREPARATION_CHECKLIST.md)** - Pre-execution checklist
- **[README_PHASE_A_READY.md](phase_a/README_PHASE_A_READY.md)** - Quick reference
- **[HUGGINGFACE_FALLBACK.md](phase_a/HUGGINGFACE_FALLBACK.md)** - Dataset download fallback system

### Setup Guides
Located in `setup/`

- **[START_HERE.md](setup/START_HERE.md)** - Initial setup instructions
- **[SETUP_ENVIRONMENT.md](setup/SETUP_ENVIRONMENT.md)** - Environment configuration
- **[COLLABORATOR_SETUP.md](setup/COLLABORATOR_SETUP.md)** - Team setup guide
- **[REMOTE_SETUP.md](setup/REMOTE_SETUP.md)** - Remote server setup

### General Guides
Located in `guides/`

- **[EVAL_GUIDE.md](guides/EVAL_GUIDE.md)** - Evaluation procedures
- **[README_EVALUATION.md](guides/README_EVALUATION.md)** - Evaluation details
- **[README_MODAL.md](guides/README_MODAL.md)** - Modal cloud platform guide
- **[MIGRATION_GUIDE.md](guides/MIGRATION_GUIDE.md)** - Migration instructions
- **[IMPLEMENTATION_SUMMARY.md](guides/IMPLEMENTATION_SUMMARY.md)** - Implementation overview
- **[SUMMARY.md](guides/SUMMARY.md)** - Project summary

## 🚀 Quick Navigation

### Getting Started
1. **New to the project?** → Start with [setup/START_HERE.md](setup/START_HERE.md)
2. **Want to run Phase A?** → Go to [phase_a/START_PHASE_A.md](phase_a/START_PHASE_A.md)
3. **Need Modal setup?** → Read [guides/README_MODAL.md](guides/README_MODAL.md)

### Troubleshooting
- **Dataset download errors?** → See [phase_a/HUGGINGFACE_FALLBACK.md](phase_a/HUGGINGFACE_FALLBACK.md)
- **Environment issues?** → Check [setup/SETUP_ENVIRONMENT.md](setup/SETUP_ENVIRONMENT.md)
- **Evaluation questions?** → Read [guides/EVAL_GUIDE.md](guides/EVAL_GUIDE.md)

## 📊 Reproduction Workflow

```
1. Setup (one-time)
   └─ docs/setup/START_HERE.md

2. Phase A: QA Evaluation (~$9-12)
   └─ docs/phase_a/START_PHASE_A.md

3. Analysis & Results
   └─ docs/guides/EVAL_GUIDE.md
```

## 🔗 Related Files

- Main README: `../README.md`
- Phase A execution script: `../run_phase_a.sh`
- Phase A launcher: `../EXECUTE_PHASE_A.sh`
- Project plan: `~/.claude/plans/typed-baking-stallman.md`
