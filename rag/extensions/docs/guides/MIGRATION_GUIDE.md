# Migration Guide: Moving to RAG-Reproduce Repository

This guide provides step-by-step instructions for safely migrating your work from the HuggingFace transformers-research-projects repository to the reproduction repository.

## Current Status

**Current Remote:** `https://github.com/huggingface/transformers-research-projects.git`
**Target Remote:** `https://github.com/GhazalArzanian/RAG-Reproduce.git`

## Issues Identified

### 1. **Hardcoded Paths**
Several files contain hardcoded paths that need to be made configurable:
- `extensions/tools/eval_rag_subset.py:25-26` - Dataset path with specific hash
- `extensions/tools/eval_rag_subset.py:102-103` - Default cache directory
- `extensions/tools/upload_dpr_data.py:16` - Local data directory reference

### 2. **Environment-Specific Files**
These should NOT be committed (now covered by .gitignore):
- `extensions/local/` directory (data caches, models, configs)
- `venv/` directories
- `__pycache__/` directories
- `.DS_Store` files

### 3. **Dependency Management**
Multiple requirements files exist:
- `requirements.txt` - Original minimal requirements
- `extensions/requirements/requirements_remote.txt` - Updated requirements for remote execution
- `extensions/requirements/requirements_frozen.txt` - Frozen versions

## Pre-Migration Checklist

- [ ] Review all files to be committed
- [ ] Verify no sensitive data or credentials
- [ ] Ensure .gitignore is properly configured
- [ ] Fix hardcoded paths in Python scripts
- [ ] Document setup process for collaborators
- [ ] Test clean installation process

## Migration Steps

### Step 1: Create a Backup

```bash
# Create a backup of your current work
cd /Users/paulhimstedt/Documents/GitHub/transformers-research-projects/rag
tar -czf ~/rag-backup-$(date +%Y%m%d).tar.gz .
echo "Backup created at: ~/rag-backup-$(date +%Y%m%d).tar.gz"
```

### Step 2: Add .gitignore

```bash
# The .gitignore file has been created
# Verify it's working:
git status --ignored
```

### Step 3: Fix Hardcoded Paths

The following files need to be updated to use environment variables:

**extensions/tools/eval_rag_subset.py:**
- Replace hardcoded dataset hash path with dynamic path detection
- Use `HF_DATASETS_CACHE` environment variable with fallback

**extensions/tools/upload_dpr_data.py:**
- Make data directory configurable via command-line argument or environment variable

See `SETUP_ENVIRONMENT.md` for the recommended approach.

### Step 4: Review Files to Commit

```bash
# See what will be committed
git add -A --dry-run
git status

# Review untracked files that should be committed
git status --short | grep "^??" | grep -v "extensions/local/" | grep -v "venv/" | grep -v "__pycache__"
```

### Step 5: Change Git Remote

```bash
# Add the reproduction repository as a new remote
git remote add reproduce https://github.com/GhazalArzanian/RAG-Reproduce.git

# Verify remotes
git remote -v

# Optional: Rename the old remote
git remote rename origin upstream

# Fetch the reproduction repository
git fetch reproduce
```

### Step 6: Prepare the Commit

```bash
# Stage only the files that should be committed
git add .gitignore
git add *.py
git add *.md
git add *.txt
git add *.sh

# Review what will be committed
git status

# If you see any files in extensions/local/ or venv/, run:
git reset HEAD extensions/local/
git reset HEAD venv/
git reset HEAD __pycache__/
```

### Step 7: Create Migration Commit

```bash
# Create a descriptive commit
git commit -m "Add RAG evaluation reproduction code

- Add Modal-based evaluation for full 21M wiki_dpr dataset
- Add subset evaluation for local testing
- Add comprehensive documentation (evaluation, setup, guides)
- Add dependency specifications for different environments
- Add .gitignore to exclude environment-specific files

Includes fixes for:
- Dataset loading with proper caching
- FAISS index building optimizations
- Python version compatibility (3.11+)
- DPR data parsing and upload utilities

Co-Authored-By: Paul Himstedt <paulhimstedt@users.noreply.github.com>"
```

### Step 8: Push to Reproduction Repository

```bash
# Push to the reproduction repository
git push reproduce main

# Or if you want to create a new branch first:
git checkout -b reproduction-setup
git push reproduce reproduction-setup
```

## Post-Migration Setup for Collaborators

Create a `COLLABORATOR_SETUP.md` file with these instructions:

### 1. Clone the Repository

```bash
git clone https://github.com/GhazalArzanian/RAG-Reproduce.git
cd RAG-Reproduce
```

### 2. Set Up Python Environment

```bash
# Create virtual environment (Python 3.11+ recommended)
python3.11 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r extensions/requirements/requirements_remote.txt
```

### 3. Configure Environment Variables

```bash
# Create .env file (or add to ~/.bashrc)
export HF_DATASETS_CACHE="./extensions/local/datasets_cache"
export HF_HOME="./extensions/local/hf_cache"
export TRANSFORMERS_CACHE="./extensions/local/transformers_cache"
```

### 4. Prepare Data Directories

```bash
# Create local directories for data and caches
mkdir -p extensions/local/{data,datasets_cache,hf_cache,transformers_cache,eval}
```

### 5. Download Required Data

```bash
# Download DPR evaluation data
# Instructions in README_EVALUATION.md
```

## Verification Steps

### For You (Before Pushing)

```bash
# 1. Verify no sensitive files
git log --stat | grep -i "password\|secret\|key\|token"

# 2. Check file sizes
git ls-files | xargs du -h | sort -rh | head -20

# 3. Test clean clone
cd /tmp
git clone /Users/paulhimstedt/Documents/GitHub/transformers-research-projects/rag test-clone
cd test-clone
# Try running setup...
```

### For Collaborators (After Pulling)

```bash
# 1. Pull latest changes
git pull origin main

# 2. Update dependencies
pip install -r extensions/requirements/requirements_remote.txt

# 3. Verify environment
python -c "import torch; import transformers; import datasets; print('✓ Dependencies OK')"

# 4. Run a simple test
python extensions/tools/eval_rag_subset.py --help
```

## Troubleshooting

### Issue: Large files in git history
```bash
# Use git-filter-repo or BFG Repo-Cleaner
git filter-branch --tree-filter 'rm -rf extensions/local/' HEAD
```

### Issue: Wrong files committed
```bash
# Before pushing, you can uncommit
git reset HEAD~1  # Keeps changes
# or
git reset --hard HEAD~1  # Discards changes
```

### Issue: Path errors when collaborators run code
```bash
# Ensure they've set up environment variables
# Check their .env file or shell configuration
```

## Best Practices Going Forward

1. **Never commit**:
   - Large model files (use HuggingFace Hub references)
   - Dataset caches
   - Personal credentials or API keys
   - Virtual environments

2. **Always commit**:
   - Source code (.py files)
   - Documentation (.md files)
   - Requirements files
   - Configuration templates (not actual configs with secrets)

3. **Use relative paths**:
   - Prefer environment variables over hardcoded paths
   - Use `os.path.join()` for cross-platform compatibility
   - Default to relative paths from project root

4. **Document everything**:
   - Update README when adding new features
   - Keep CHANGELOG for significant changes
   - Add docstrings to functions
   - Comment non-obvious code

## Next Steps

1. Review this guide and `SETUP_ENVIRONMENT.md`
2. Fix the hardcoded paths in the identified files
3. Test the changes locally
4. Follow the migration steps above
5. Share `COLLABORATOR_SETUP.md` with your team

## Support

If you encounter issues:
1. Check existing documentation (README_*.md files)
2. Review git status and git diff before committing
3. Ask team members if unsure about including a file
4. When in doubt, don't commit large binary files

---

**Created:** 2026-01-21
**Repository:** https://github.com/GhazalArzanian/RAG-Reproduce.git
