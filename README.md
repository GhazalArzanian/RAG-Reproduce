# RAG Reproduction

This repository contains code for reproducing RAG (Retrieval-Augmented Generation) models for academic research purposes.

RAG models tackle knowledge-intensive NLP tasks by combining a seq2seq model with a retrieval mechanism that provides relevant context documents at training and evaluation time.

Read more about RAG: https://arxiv.org/abs/2005.11401

## Repository Structure

### rag/
Main RAG implementation with fixed question encoder and trainable generator.

- Fine-tuning scripts for RAG models
- Evaluation scripts (end-to-end and retrieval-only)
- Support for both PyTorch and Ray distributed retrieval
- Custom knowledge dataset creation tools

See [rag/README.md](rag/README.md) for detailed documentation.

### rag-end2end-retriever/
Extended RAG implementation enabling end-to-end training including the DPR context encoder.

See [rag-end2end-retriever/README.md](rag-end2end-retriever/README.md) for detailed documentation.

## Quick Start

```bash
# Install dependencies
cd rag/
pip install -r requirements.txt

# See individual README files for usage instructions
```

## Authors
@patrickvonplaten and @lhoestq

## License
Apache License 2.0
