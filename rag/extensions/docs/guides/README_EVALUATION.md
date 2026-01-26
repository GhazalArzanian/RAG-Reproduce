# RAG Evaluation - Complete Guide

## Overview

This repository contains evaluation scripts for Facebook's RAG (Retrieval-Augmented Generation) model on DPR datasets.

**Two Evaluation Modes**:
1. **Subset Mode** - Works locally on M4 Pro with ~1.3M passages (10 of 161 files)
2. **Full Mode** - Requires 32GB+ RAM, uses complete 21M passage dataset

## Quick Start - Local Testing (Subset Mode)

### Prerequisites
```bash
python --version  # Requires Python 3.8+
pip install -r extensions/requirements/requirements_remote.txt
```

### Run Subset Evaluation

**Retrieval Only** (~10 seconds):
```bash
cd extensions/local/eval
./run_eval_subset.sh
```

**End-to-End** (~10 minutes):
```bash
cd extensions/local/eval
EVAL_MODE=e2e ./run_eval_subset.sh
```

### Results
- **Retrieval output**: `extensions/local/data/dpr_data/test_subset/test-100.subset_retrieval_preds.tsv`
- **E2E output**: `extensions/local/data/dpr_data/test_subset/test-100.subset_e2e_preds.txt`

**Note**: Subset scores will be lower than full dataset (Precision@1 ~23% vs ~50-60%) because many relevant documents aren't in the 10-file subset.

## Full Dataset Evaluation (Remote Required)

### Requirements
- **Hardware**: 32GB+ RAM (64GB recommended)
- **Time**: 5-30 minutes per evaluation
- **Cost**: ~$0.20 on AWS/GCP for both evaluations

### Setup on Remote Machine

```bash
# 1. Clone repository
git clone <your-repo-url>
cd transformers-research-projects/rag

# 2. Run setup script
chmod +x extensions/setup/setup_remote.sh
./extensions/setup/setup_remote.sh

# 3. Run evaluation
cd extensions/local/eval
./run_eval_retrieval.sh  # Retrieval: 5-15 min
./run_eval_e2e.sh         # E2E: 10-30 min
```

**Detailed remote setup**: See [REMOTE_SETUP.md](REMOTE_SETUP.md)

## File Structure

```
rag/
├── eval_rag.py                    # Main evaluation script
├── extensions/tools/eval_rag_subset.py             # Subset version (local-friendly)
├── utils_rag.py                   # Metrics (EM, F1, Precision@k)
│
├── extensions/local/
│   ├── eval/
│   │   ├── run_eval_retrieval.sh  # Full retrieval evaluation
│   │   ├── run_eval_e2e.sh        # Full E2E evaluation
│   │   └── run_eval_subset.sh     # Subset evaluation (both modes)
│   │
│   ├── data/dpr_data/
│   │   ├── biencoder-nq-dev.*     # 6,515 questions
│   │   ├── biencoder-trivia-dev.* # 8,837 questions
│   │   └── test_subset/           # 100 question test set
│   │
│   └── datasets_cache/            # 73GB wiki_dpr dataset (161 files)
│
├── extensions/requirements/requirements_remote.txt        # Dependencies for remote execution
├── extensions/setup/setup_remote.sh               # Automated remote setup
├── REMOTE_SETUP.md               # Detailed remote guide
└── EVALUATION_SUMMARY.md         # Technical analysis
```

## Evaluation Modes Explained

### Retrieval Evaluation
Tests document retrieval quality.

**Input**: Questions
**Output**: Top-k document titles
**Metric**: Precision@k (% of relevant docs in top-k)

```bash
# Example output (tab-separated titles):
Great Lakes  Great Lakes  Great Lakes  Lake Michigan  Lake Ontario
```

### End-to-End Evaluation
Tests full QA pipeline (retrieval + generation).

**Input**: Questions
**Output**: Generated answers
**Metric**: EM (Exact Match) and F1 scores

```bash
# Example:
# Q: "where do the great lakes meet the ocean"
# A: "they don't meet the ocean"
```

## Configuration Options

### Dataset Selection
```bash
# Edit extensions/local/config/env.sh or use environment variables:
export DPR_DATASET_NAME="biencoder-nq-dev"     # Default: 6,515 questions
export DPR_DATASET_NAME="biencoder-trivia-dev" # Alternative: 8,837 questions
```

### Model Selection
```bash
export MODEL_NAME_OR_PATH="facebook/rag-sequence-nq"  # Default
export MODEL_NAME_OR_PATH="facebook/rag-token-nq"     # Alternative
```

### Performance Tuning
```bash
# Retrieval
N_DOCS=10 K=5 EVAL_BATCH_SIZE=16 ./run_eval_retrieval.sh

# E2E
NUM_BEAMS=8 MAX_LENGTH=100 EVAL_BATCH_SIZE=4 ./run_eval_e2e.sh
```

## Expected Performance

### Full Dataset (21M passages)
| Metric | Expected Value |
|--------|---------------|
| Precision@1 | 50-60% |
| Precision@5 | 60-70% |
| Exact Match (EM) | 40-45% |
| F1 Score | 50-55% |

### Subset Dataset (~1.3M passages)
| Metric | Expected Value |
|--------|---------------|
| Precision@1 | 20-30% |
| EM | 15-25% |
| F1 | 25-35% |

*Lower scores are expected due to smaller knowledge base*

## Common Issues & Solutions

### Out of Memory (OOM)
```bash
# Reduce batch size
EVAL_BATCH_SIZE=4 ./run_eval_retrieval.sh

# Or use subset mode
./run_eval_subset.sh
```

### Timeout Downloading Dataset
- Transfer pre-downloaded data from local machine
- Use cloud instance with faster network
- See REMOTE_SETUP.md for data transfer guide

### Slow Execution
- Normal for E2E (beam search is compute-intensive)
- Use GPU if available (automatic detection)
- Reduce NUM_BEAMS for faster generation (lower quality)

## Customization

### Test on Custom Dataset
```bash
cd extensions/local/eval

# Set custom paths
EVAL_SET="/path/to/questions.txt" \
GOLD_DATA_PATH="/path/to/gold_answers.txt" \
PREDICTIONS_PATH="/path/to/output.txt" \
./run_eval_e2e.sh
```

### Change Number of Files in Subset
Edit `extensions/tools/eval_rag_subset.py`:
```python
NUM_ARROW_FILES = 20  # Use 20 instead of 10 files (~2.6M passages)
```

## Development & Testing

### Run Subset Evaluation (Fastest)
```bash
cd extensions/local/eval
./run_eval_subset.sh  # ~10 seconds for retrieval
```

### Debug Mode
```bash
# Print retrieved documents
PRINT_DOCS=true ./run_eval_retrieval.sh

# Print generated answers
PRINT_PREDICTIONS=true ./run_eval_e2e.sh
```

### Force Recalculation
```bash
# Ignore cached predictions
RECALCULATE=true ./run_eval_retrieval.sh
```

## Cloud Platform Quick Links

### AWS EC2
```bash
# Launch r6i.xlarge (32GB RAM)
aws ec2 run-instances \
  --image-id ami-0c55b159cbfafe1f0 \
  --instance-type r6i.xlarge \
  --key-name your-key
```

### Google Cloud
```bash
# Launch n2-highmem-4 (32GB RAM)
gcloud compute instances create rag-eval \
  --machine-type=n2-highmem-4 \
  --zone=us-central1-a
```

### Google Colab Pro+
Open notebook at: `https://colab.research.google.com`
Runtime → Change runtime type → High-RAM

## Support & Resources

- **Technical Analysis**: [EVALUATION_SUMMARY.md](EVALUATION_SUMMARY.md)
- **Remote Setup Guide**: [REMOTE_SETUP.md](REMOTE_SETUP.md)
- **Original RAG Paper**: https://arxiv.org/abs/2005.11401
- **HuggingFace Model**: https://huggingface.co/facebook/rag-sequence-nq

## Citation

If you use this evaluation code, please cite:

```bibtex
@inproceedings{lewis2020retrieval,
  title={Retrieval-augmented generation for knowledge-intensive nlp tasks},
  author={Lewis, Patrick and Perez, Ethan and Piktus, Aleksandra and Petroni, Fabio and Karpukhin, Vladimir and Goyal, Naman and K{\"u}ttler, Heinrich and Lewis, Mike and Yih, Wen-tau and Rockt{\"a}schel, Tim and others},
  booktitle={Advances in Neural Information Processing Systems},
  volume={33},
  pages={9459--9474},
  year={2020}
}
```
