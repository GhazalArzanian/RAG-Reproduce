# Collaborator Setup Guide

Welcome! This guide will help you set up the RAG reproduction environment on your local machine.

## Prerequisites

- Python 3.11 or higher
- Git
- 8GB+ RAM (16GB+ recommended for full dataset)
- 50GB+ free disk space

## Quick Setup (5 minutes)

```bash
# 1. Clone the repository
git clone https://github.com/GhazalArzanian/RAG-Reproduce.git
cd RAG-Reproduce

# 2. Run the setup script
chmod +x extensions/setup/setup.sh
./extensions/setup/setup.sh

# 3. Activate the environment
source venv/bin/activate

# 4. Verify installation
python -c "import torch, transformers, datasets; print('✓ All dependencies installed')"
```

If the quick setup worked, skip to [Running Your First Evaluation](#running-your-first-evaluation).

## Detailed Setup

### Step 1: Clone Repository

```bash
git clone https://github.com/GhazalArzanian/RAG-Reproduce.git
cd RAG-Reproduce
```

### Step 2: Create Virtual Environment

```bash
# Create virtual environment with Python 3.11
python3.11 -m venv venv

# Activate it
source venv/bin/activate  # On macOS/Linux
# or
venv\Scripts\activate     # On Windows
```

### Step 3: Install Dependencies

```bash
# Install from requirements file
pip install --upgrade pip
pip install -r extensions/requirements/requirements_remote.txt

# Verify installation
pip list | grep -E "torch|transformers|datasets|faiss"
```

Expected output:
```
datasets          3.6.0
faiss-cpu         1.7.4
torch             2.0.0
transformers      4.35.0
```

### Step 4: Set Up Directory Structure

```bash
# Create local directories
mkdir -p extensions/local/{datasets_cache,hf_cache,transformers_cache,data/dpr_data,eval}
```

### Step 5: Configure Environment Variables

```bash
# Create .env file
cat > .env << 'EOF'
# RAG Project Environment
HF_DATASETS_CACHE=./extensions/local/datasets_cache
HF_HOME=./extensions/local/hf_cache
TRANSFORMERS_CACHE=./extensions/local/transformers_cache
DPR_DATA_DIR=./extensions/local/data/dpr_data
EOF

# Load environment variables
set -a
source .env
set +a
```

### Step 6: Download Evaluation Data

```bash
# Download DPR evaluation data
# The data will be downloaded automatically on first run
# Or manually download from HuggingFace:

python -c "
from datasets import load_dataset
dataset = load_dataset('wiki_dpr', 'psgs_w100.nq.exact')
print('Dataset downloaded successfully')
"
```

## Verify Setup

### Test 1: Check Dependencies

```bash
python << 'EOF'
import sys
import torch
import transformers
import datasets
import faiss

print(f"Python: {sys.version}")
print(f"PyTorch: {torch.__version__}")
print(f"Transformers: {transformers.__version__}")
print(f"Datasets: {datasets.__version__}")
print(f"FAISS: {faiss.__version__}")
print("\n✓ All dependencies OK")
EOF
```

### Test 2: Check Environment

```bash
python << 'EOF'
import os
from pathlib import Path

required_vars = {
    'HF_DATASETS_CACHE': './extensions/local/datasets_cache',
    'HF_HOME': './extensions/local/hf_cache',
    'TRANSFORMERS_CACHE': './extensions/local/transformers_cache',
}

print("Environment Variables:")
for var, default in required_vars.items():
    value = os.environ.get(var, f"NOT SET (default: {default})")
    path = Path(os.environ.get(var, default))
    exists = "✓" if path.exists() else "✗"
    print(f"{exists} {var}: {value}")

print("\n✓ Environment check complete")
EOF
```

### Test 3: Check Paths

```bash
python << 'EOF'
from pathlib import Path

dirs = [
    'extensions/local/datasets_cache',
    'extensions/local/hf_cache',
    'extensions/local/transformers_cache',
    'extensions/local/data/dpr_data',
    'extensions/local/eval',
]

print("Directory Structure:")
for d in dirs:
    path = Path(d)
    status = "✓" if path.exists() else "✗ MISSING"
    print(f"{status} {d}")

print("\n✓ Directory check complete")
EOF
```

## Running Your First Evaluation

### Option 1: Subset Evaluation (Local, Fast)

```bash
# Run evaluation on a small subset (10 files)
python extensions/tools/eval_rag_subset.py \
    --model_name_or_path facebook/rag-sequence-nq \
    --evaluation_set extensions/local/data/dpr_data/biencoder-nq-dev.questions \
    --gold_data_path extensions/local/data/dpr_data/biencoder-nq-dev.answers \
    --predictions_path predictions.txt \
    --eval_batch_size 8 \
    --num_beams 4
```

### Option 2: Modal Evaluation (Cloud, Full Dataset)

```bash
# Install Modal
pip install modal

# Authenticate with Modal
modal token new

# Run full evaluation
modal run extensions/modal/modal_rag_eval.py::run_e2e \
    --model facebook/rag-sequence-nq \
    --dataset biencoder-nq-dev
```

## Common Issues and Solutions

### Issue: "No module named 'transformers'"

```bash
# Ensure virtual environment is activated
source venv/bin/activate

# Reinstall dependencies
pip install -r extensions/requirements/requirements_remote.txt
```

### Issue: "CUDA not available"

This is expected if you don't have a GPU. The code will automatically use CPU.

```python
# Check device
python -c "import torch; print(f'Using: {torch.device(\"cuda\" if torch.cuda.is_available() else \"cpu\")}')"
```

### Issue: "Dataset not found"

```bash
# Download dataset manually
python -c "
from datasets import load_dataset
load_dataset('wiki_dpr', 'psgs_w100.nq.exact', cache_dir='./extensions/local/datasets_cache')
"
```

### Issue: "Permission denied"

```bash
# Fix permissions
chmod -R u+w extensions/local/
```

### Issue: "Out of memory"

```bash
# Use subset evaluation instead of full dataset
python extensions/tools/eval_rag_subset.py ...

# Or reduce batch size
--eval_batch_size 4
```

## Project Structure

```
RAG-Reproduce/
├── eval_rag.py                 # Original evaluation script
├── extensions/tools/eval_rag_subset.py          # Subset evaluation (local)
├── extensions/modal/modal_rag_eval.py           # Full evaluation (Modal cloud)
├── extensions/tools/upload_dpr_data.py          # Upload data to Modal
├── requirements.txt            # Minimal dependencies
├── extensions/requirements/requirements_remote.txt     # Full dependencies
├── .gitignore                  # Git ignore rules
├── README.md                   # Project overview
├── MIGRATION_GUIDE.md          # Migration instructions
├── SETUP_ENVIRONMENT.md        # Environment setup
├── COLLABORATOR_SETUP.md       # This file
└── extensions/local/                      # Local data (not in git)
    ├── datasets_cache/         # HuggingFace datasets
    ├── hf_cache/              # Model cache
    ├── transformers_cache/    # Transformers cache
    ├── data/                  # Raw data files
    └── eval/                  # Evaluation results
```

## Development Workflow

### 1. Pull Latest Changes

```bash
git pull origin main
```

### 2. Create a Feature Branch

```bash
git checkout -b feature/your-feature-name
```

### 3. Make Changes

Edit files, test locally...

### 4. Commit Changes

```bash
# Stage changes
git add file1.py file2.py

# Commit with descriptive message
git commit -m "Add feature X: description of changes"
```

### 5. Push Changes

```bash
# Push to your branch
git push origin feature/your-feature-name
```

### 6. Create Pull Request

Go to GitHub and create a pull request from your branch to main.

## Best Practices

### DO:
✓ Always activate the virtual environment before working
✓ Pull latest changes before starting work
✓ Test your changes locally before committing
✓ Write descriptive commit messages
✓ Add documentation for new features
✓ Ask questions if something is unclear

### DON'T:
✗ Commit files in `extensions/local/` directory
✗ Commit large model files or datasets
✗ Commit your virtual environment (`venv/`)
✗ Use hardcoded absolute paths
✗ Push directly to main without review

## Getting Help

### Documentation
- **README_EVALUATION.md** - Evaluation instructions
- **README_MODAL.md** - Modal cloud setup
- **SETUP_ENVIRONMENT.md** - Environment configuration details

### Troubleshooting
1. Check existing documentation files
2. Search for similar issues in git history
3. Ask team members on Slack/Discord
4. Check HuggingFace documentation

### Useful Commands

```bash
# Check Python version
python --version

# List installed packages
pip list

# Check git status
git status

# View recent commits
git log --oneline -10

# Check disk space
df -h .

# Check memory usage
free -h  # Linux
vm_stat  # macOS
```

## Next Steps

1. **Read the documentation**
   - README.md - Project overview
   - README_EVALUATION.md - Evaluation guide
   - SETUP_ENVIRONMENT.md - Advanced configuration

2. **Run a test evaluation**
   - Start with subset evaluation
   - Review the results
   - Compare with expected outputs

3. **Explore the code**
   - Read eval_rag.py to understand the pipeline
   - Check extensions/modal/modal_rag_eval.py for cloud setup
   - Review utils_rag.py for helper functions

4. **Join the team**
   - Introduce yourself
   - Ask about current tasks
   - Pick an issue to work on

## Support

If you encounter issues not covered here:
1. Check the troubleshooting section
2. Review other documentation files
3. Contact the team lead
4. Create an issue on GitHub

---

**Welcome to the team!** 🎉

We're excited to have you contribute to reproducing RAG model results. If you have any questions or suggestions for improving this guide, please let us know!
