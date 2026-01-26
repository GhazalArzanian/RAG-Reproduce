# Environment Setup Guide

This guide explains how to properly configure paths and environment variables for the RAG reproduction project.

## Overview

This project uses environment variables and configurable paths to ensure portability across different systems. This allows each collaborator to run the code without modifying source files.

## Environment Variables

### Core Variables

```bash
# HuggingFace datasets cache
export HF_DATASETS_CACHE="${PWD}/extensions/local/datasets_cache"

# HuggingFace models cache
export HF_HOME="${PWD}/extensions/local/hf_cache"

# Transformers cache
export TRANSFORMERS_CACHE="${PWD}/extensions/local/transformers_cache"

# Optional: DPR data directory
export DPR_DATA_DIR="${PWD}/extensions/local/data/dpr_data"
```

### Setting Up Environment Variables

#### Option 1: Using .env file (Recommended)

```bash
# Create a .env file in the project root
cat > .env << 'EOF'
# RAG Reproduction Environment Configuration
HF_DATASETS_CACHE=./extensions/local/datasets_cache
HF_HOME=./extensions/local/hf_cache
TRANSFORMERS_CACHE=./extensions/local/transformers_cache
DPR_DATA_DIR=./extensions/local/data/dpr_data
EOF

# Load the environment variables
source .env  # or use `set -a; source .env; set +a` for automatic export
```

#### Option 2: Shell Configuration

Add to your `~/.bashrc` or `~/.zshrc`:

```bash
# RAG Reproduction Project
export RAG_PROJECT_ROOT="$HOME/projects/RAG-Reproduce"
export HF_DATASETS_CACHE="$RAG_PROJECT_ROOT/extensions/local/datasets_cache"
export HF_HOME="$RAG_PROJECT_ROOT/extensions/local/hf_cache"
export TRANSFORMERS_CACHE="$RAG_PROJECT_ROOT/extensions/local/transformers_cache"
export DPR_DATA_DIR="$RAG_PROJECT_ROOT/extensions/local/data/dpr_data"
```

#### Option 3: Per-Session

```bash
# Run before each session
cd /path/to/RAG-Reproduce
export HF_DATASETS_CACHE="$(pwd)/extensions/local/datasets_cache"
export HF_HOME="$(pwd)/extensions/local/hf_cache"
export TRANSFORMERS_CACHE="$(pwd)/extensions/local/transformers_cache"
```

## Directory Structure

Create the necessary directories:

```bash
# From project root
mkdir -p extensions/local/{datasets_cache,hf_cache,transformers_cache,data/dpr_data,eval,config}

# Verify structure
tree -L 3 extensions/local/
```

Expected structure:
```
extensions/local/
├── datasets_cache/     # HuggingFace datasets cache
├── hf_cache/          # HuggingFace hub cache
├── transformers_cache/# Transformers model cache
├── data/              # Raw data files
│   └── dpr_data/      # DPR evaluation datasets
├── eval/              # Evaluation results
└── extensions/config/            # Local configuration files
```

## Configuration Priority

The scripts follow this priority order for paths:

1. **Command-line arguments** (highest priority)
2. **Environment variables**
3. **Default relative paths** (lowest priority)

### Example: extensions/tools/eval_rag_subset.py

```python
# Priority order:
cache_dir = (
    args.cache_dir or                    # 1. CLI argument
    os.environ.get("HF_DATASETS_CACHE")  # 2. Environment variable
    or "./extensions/local/datasets_cache"          # 3. Default
)
```

## Platform-Specific Notes

### macOS / Linux

```bash
# Shell script helper (save as setup_env.sh)
#!/bin/bash
export HF_DATASETS_CACHE="$(pwd)/extensions/local/datasets_cache"
export HF_HOME="$(pwd)/extensions/local/hf_cache"
export TRANSFORMERS_CACHE="$(pwd)/extensions/local/transformers_cache"

# Usage
source setup_env.sh
```

### Windows

```powershell
# PowerShell script (save as setup_env.ps1)
$env:HF_DATASETS_CACHE = "$PWD\local\datasets_cache"
$env:HF_HOME = "$PWD\local\hf_cache"
$env:TRANSFORMERS_CACHE = "$PWD\local\transformers_cache"

# Usage
. .\setup_env.ps1
```

## Verification

### Check Environment Variables

```bash
# Verify all variables are set
python << 'EOF'
import os
vars_to_check = [
    'HF_DATASETS_CACHE',
    'HF_HOME',
    'TRANSFORMERS_CACHE'
]
for var in vars_to_check:
    value = os.environ.get(var, 'NOT SET')
    print(f"{var}: {value}")
EOF
```

### Test Data Access

```bash
# Test dataset cache
python -c "
from pathlib import Path
import os
cache_dir = Path(os.environ.get('HF_DATASETS_CACHE', './extensions/local/datasets_cache'))
print(f'Cache directory: {cache_dir}')
print(f'Exists: {cache_dir.exists()}')
print(f'Writable: {os.access(cache_dir, os.W_OK) if cache_dir.exists() else False}')
"
```

## Common Issues

### Issue 1: Permission Denied

```bash
# Ensure directories are writable
chmod -R u+w extensions/local/
```

### Issue 2: Path Not Found

```bash
# Create missing directories
mkdir -p extensions/local/{datasets_cache,hf_cache,transformers_cache}
```

### Issue 3: Environment Variables Not Persisting

```bash
# Add to shell config for persistence
echo 'export HF_DATASETS_CACHE="$HOME/RAG-Reproduce/extensions/local/datasets_cache"' >> ~/.bashrc
source ~/.bashrc
```

### Issue 4: Dataset Hash Mismatch

The wiki_dpr dataset path includes a hash that may change:
```
extensions/local/datasets_cache/wiki_dpr/psgs_w100.nq.exact-2ac68f9d64417cf4/0.0.0/[hash]/
```

The code now dynamically finds the correct path instead of using hardcoded values.

## Best Practices

1. **Never commit the extensions/local/ directory**
   - It's in .gitignore for a reason
   - Contains large cached files

2. **Use relative paths in code**
   ```python
   # Good
   cache_dir = os.environ.get('HF_DATASETS_CACHE', './extensions/local/datasets_cache')

   # Bad
   cache_dir = '/Users/myname/project/extensions/local/datasets_cache'
   ```

3. **Document custom paths**
   - If you use non-standard paths, document them
   - Share setup scripts with team

4. **Validate paths at runtime**
   ```python
   if not Path(cache_dir).exists():
       raise FileNotFoundError(f"Cache directory not found: {cache_dir}")
   ```

## Quick Start Commands

```bash
# 1. Clone repository
git clone https://github.com/GhazalArzanian/RAG-Reproduce.git
cd RAG-Reproduce

# 2. Create structure
mkdir -p extensions/local/{datasets_cache,hf_cache,transformers_cache,data/dpr_data}

# 3. Set environment
export HF_DATASETS_CACHE="$(pwd)/extensions/local/datasets_cache"
export HF_HOME="$(pwd)/extensions/local/hf_cache"
export TRANSFORMERS_CACHE="$(pwd)/extensions/local/transformers_cache"

# 4. Install dependencies
python3.11 -m venv venv
source venv/bin/activate
pip install -r extensions/requirements/requirements_remote.txt

# 5. Verify setup
python -c "import torch; import transformers; print('✓ Setup complete')"
```

## Additional Resources

- **HuggingFace Caching**: https://huggingface.co/docs/datasets/cache
- **Transformers Environment**: https://huggingface.co/docs/transformers/installation#cache-setup
- **Python pathlib**: https://docs.python.org/3/library/pathlib.html

---

**Note:** Always verify your environment setup before running evaluations, especially on new machines or after pulling updates.
