# RAG Evaluation - Remote Execution Guide

This guide explains how to run the full RAG evaluation with the complete 21M passage dataset on a remote machine with adequate resources.

## Requirements

### Hardware
- **Minimum**: 32GB RAM, 20GB disk space
- **Recommended**: 64GB RAM, 50GB disk space, GPU (optional, speeds up generation)
- **CPU**: Any modern multi-core processor

### Software
- Python 3.8 or higher
- pip package manager
- Git (for cloning the repository)

## Quick Start

### 1. Clone and Setup

```bash
# Clone the repository
git clone <your-repo-url>
cd transformers-research-projects/rag

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import transformers, datasets, faiss; print('All dependencies installed!')"
```

### 2. Download Data (if not already present)

The evaluation scripts will attempt to download data automatically. If you have the data locally, copy it to the remote machine:

```bash
# From local machine:
tar -czf rag-data.tar.gz extensions/local/data/dpr_data extensions/local/datasets_cache
scp rag-data.tar.gz user@remote:/path/to/rag/

# On remote machine:
cd /path/to/rag
tar -xzf rag-data.tar.gz
```

### 3. Run Full Evaluation

#### Retrieval Evaluation (5-15 minutes)
```bash
cd extensions/local/eval
./run_eval_retrieval.sh
```

Expected output:
```
Precision@1: ~0.50-0.60
```

#### End-to-End Evaluation (10-30 minutes)
```bash
cd extensions/local/eval
./run_eval_e2e.sh
```

Expected output:
```
Exact Match (EM): ~0.40-0.45
F1 Score: ~0.50-0.55
```

## Detailed Setup

### Method 1: Fresh Setup (No Local Data)

```bash
# 1. Setup environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Download evaluation data
cd extensions/local/scripts
./download_dpr_eval.sh
cd ../..

# 3. Run evaluation
cd extensions/local/eval
./run_eval_retrieval.sh  # Retrieval only
# OR
./run_eval_e2e.sh         # Full pipeline
```

### Method 2: Transfer Existing Data

If you have the data locally (recommended to save download time):

```bash
# On local machine:
cd /path/to/rag
tar -czf rag-complete.tar.gz \
  extensions/local/data \
  extensions/local/datasets_cache \
  extensions/local/hf_cache \
  *.py \
  extensions/local/eval \
  extensions/local/config \
  requirements.txt

# Transfer to remote
scp rag-complete.tar.gz user@remote-host:/path/to/

# On remote machine:
mkdir -p rag && cd rag
tar -xzf ../rag-complete.tar.gz
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run evaluation
cd extensions/local/eval
./run_eval_retrieval.sh
```

## Configuration

### Environment Variables

Edit `extensions/local/config/env.sh` to customize:

```bash
# Dataset selection
export DPR_DATASET_NAME="biencoder-nq-dev"  # or biencoder-trivia-dev, etc.

# Model selection
export MODEL_NAME_OR_PATH="facebook/rag-sequence-nq"  # or facebook/rag-token-nq

# Performance tuning
export EVAL_BATCH_SIZE=8  # Increase if you have more RAM
export N_DOCS=5           # Number of documents to retrieve
```

### Evaluation Parameters

#### Retrieval Evaluation
```bash
# Custom parameters
MODEL_NAME_OR_PATH=facebook/rag-token-nq \
N_DOCS=10 \
K=5 \
EVAL_BATCH_SIZE=16 \
./run_eval_retrieval.sh
```

#### E2E Evaluation
```bash
# Custom parameters
MODEL_NAME_OR_PATH=facebook/rag-sequence-nq \
N_DOCS=10 \
NUM_BEAMS=8 \
MAX_LENGTH=100 \
EVAL_BATCH_SIZE=4 \
./run_eval_e2e.sh
```

## Cloud Platform Guides

### AWS EC2

**Recommended Instance**: r6i.xlarge or r6i.2xlarge
- r6i.xlarge: 32GB RAM, 4 vCPUs (~$0.252/hr)
- r6i.2xlarge: 64GB RAM, 8 vCPUs (~$0.504/hr)

```bash
# 1. Launch instance (Ubuntu 22.04 LTS)
# 2. SSH into instance
ssh -i your-key.pem ubuntu@ec2-xx-xx-xx-xx.compute.amazonaws.com

# 3. Setup
sudo apt update && sudo apt install -y python3-pip git
git clone <your-repo-url>
cd transformers-research-projects/rag
pip3 install -r requirements.txt

# 4. Run evaluation
cd extensions/local/eval
./run_eval_retrieval.sh
```

### Google Cloud Platform

**Recommended Instance**: n2-highmem-4 or n2-highmem-8
- n2-highmem-4: 32GB RAM, 4 vCPUs (~$0.237/hr)
- n2-highmem-8: 64GB RAM, 8 vCPUs (~$0.475/hr)

```bash
# Similar setup to AWS
# Use Google Cloud Console or gcloud CLI to create instance
gcloud compute instances create rag-eval \
  --machine-type=n2-highmem-4 \
  --zone=us-central1-a \
  --image-family=ubuntu-2204-lts \
  --image-project=ubuntu-os-cloud
```

### Google Colab Pro+

Colab Pro+ provides ~50GB RAM which is sufficient:

```python
# In a Colab notebook:
!git clone <your-repo-url>
%cd transformers-research-projects/rag
!pip install -r requirements.txt

# Run evaluation
!cd extensions/local/eval && ./run_eval_retrieval.sh
```

## Monitoring Progress

### Watch Evaluation Progress
```bash
# In separate terminal
tail -f extensions/local/output/retrieval/biencoder-nq-dev_predictions.txt
# OR
tail -f extensions/local/output/e2e/biencoder-nq-dev_predictions.txt
```

### Check Resource Usage
```bash
# Monitor memory and CPU
htop
# OR
watch -n 1 'free -h && ps aux | grep python | head -5'
```

## Troubleshooting

### Out of Memory Errors

If you encounter OOM errors even with 32GB RAM:

1. **Reduce batch size**:
   ```bash
   EVAL_BATCH_SIZE=4 ./run_eval_retrieval.sh
   ```

2. **Use subset evaluation** (for testing):
   ```bash
   ./run_eval_subset.sh  # Uses ~1.3M passages instead of 21M
   ```

### Slow Download Speed

If dataset download is slow:

1. Set a faster mirror (if available)
2. Download separately using wget/curl with resume capability
3. Transfer pre-downloaded data from local machine

### CUDA Errors (if using GPU)

```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Force CPU usage if needed
export CUDA_VISIBLE_DEVICES=""
./run_eval_retrieval.sh
```

## Expected Runtime

With recommended hardware (64GB RAM, 8 cores):

| Evaluation Type | Dataset Size | Expected Time |
|-----------------|--------------|---------------|
| Retrieval | 6,515 questions | 5-15 minutes |
| E2E | 6,515 questions | 10-30 minutes |
| Retrieval | 58,880 questions (train set) | 45-90 minutes |
| E2E | 58,880 questions (train set) | 90-180 minutes |

## Output Files

After evaluation completes:

### Retrieval Evaluation
- **Predictions**: `extensions/local/data/dpr_data/<dataset>.retrieval_preds.tsv`
  - Tab-separated document titles (top-k per question)
- **Metrics**: Printed to console (Precision@k)

### E2E Evaluation
- **Predictions**: `extensions/local/data/dpr_data/<dataset>.e2e_preds.txt`
  - One answer per line
- **Metrics**: Printed to console (EM and F1 scores)

## Cost Estimation

### AWS EC2 (r6i.xlarge, 32GB RAM)
- Retrieval eval: ~$0.05 (15 min)
- E2E eval: ~$0.13 (30 min)
- **Total for both**: ~$0.18

### GCP (n2-highmem-4, 32GB RAM)
- Similar to AWS: ~$0.15-0.20 total

### Colab Pro+ ($50/month)
- Included in subscription, unlimited runs

## Next Steps

After successful evaluation:

1. **Analyze results**: Compare Precision@k, EM, and F1 scores
2. **Run ablations**: Test different N_DOCS, beam sizes, models
3. **Error analysis**: Use `PRINT_PREDICTIONS=true` to inspect failures
4. **Different datasets**: Try biencoder-trivia-dev or training sets

## Support

If you encounter issues:
1. Check logs in background task output files
2. Verify data files exist in expected locations
3. Ensure sufficient disk space (df -h)
4. Check memory usage during execution (free -h)
