#!/usr/bin/env python3
"""
Modal RAG Evaluation - Cloud execution for full 21M-passage wiki_dpr dataset

This script migrates the RAG evaluation system to Modal's cloud platform to handle
the full dataset that requires 40-60GB RAM for FAISS index building.

Usage:
    # One-time setup
    modal run modal_rag_eval.py::setup_all

    # Run retrieval evaluation
    modal run modal_rag_eval.py::run_retrieval --model facebook/rag-sequence-nq --dataset biencoder-nq-dev --k 1

    # Run E2E evaluation (recommended)
    modal run modal_rag_eval.py::run_e2e --model facebook/rag-sequence-nq --dataset biencoder-nq-dev

    # Download results
    modal volume get evaluation-results /results/ ./results/
"""

import os
import re
import string
import time
from collections import Counter
from pathlib import Path
from typing import List, Dict

import modal

# ============================================================================
# Modal App Definition with Volumes
# ============================================================================

app = modal.App("rag-evaluation")

# Define volumes for persistent storage
wiki_dpr_volume = modal.Volume.from_name("wiki-dpr-dataset", create_if_missing=True)
faiss_index_volume = modal.Volume.from_name("faiss-index-cache", create_if_missing=True)
hf_model_volume = modal.Volume.from_name("hf-model-cache", create_if_missing=True)
results_volume = modal.Volume.from_name("evaluation-results", create_if_missing=True)
dpr_data_volume = modal.Volume.from_name("dpr-evaluation-data", create_if_missing=True)

# Define Modal image with dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install([
        "torch>=2.0.0",
        "transformers>=4.35.0",
        "datasets==3.6.0",  # Pin to 3.x for trust_remote_code support
        "faiss-cpu>=1.7.4",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "tqdm>=4.65.0",
        "pyarrow>=14.0.0",
    ])
    .env({
        "HF_HOME": "/models",
        "HF_DATASETS_CACHE": "/data",
        "TRANSFORMERS_CACHE": "/models/transformers",
    })
)

# ============================================================================
# Scoring Functions (from utils_rag.py)
# ============================================================================

def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction: str, ground_truth: str) -> float:
    """Calculate F1 score between prediction and ground truth."""
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def exact_match_score(prediction: str, ground_truth: str) -> bool:
    """Check if prediction exactly matches ground truth after normalization."""
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def metric_max_over_ground_truths(metric_fn, prediction: str, ground_truths: List[str]):
    """Calculate metric over all ground truths and return the maximum."""
    return max(metric_fn(prediction, gt) for gt in ground_truths)


# ============================================================================
# Setup Functions (One-Time)
# ============================================================================

@app.local_entrypoint()
def setup_dpr_data():
    """Upload DPR evaluation data files from local machine to Modal volume."""
    from pathlib import Path

    print("=" * 80)
    print("SETUP: Uploading DPR evaluation data to Modal volume")
    print("=" * 80)

    local_data_dir = Path("local/data/dpr_data")

    if not local_data_dir.exists():
        raise FileNotFoundError(
            f"Local DPR data directory not found: {local_data_dir}\n"
            "Please ensure you have the evaluation data in local/data/dpr_data/"
        )

    # Get list of files to upload
    files = list(local_data_dir.glob("*"))
    files = [f for f in files if f.is_file()]

    if not files:
        raise FileNotFoundError(f"No files found in {local_data_dir}")

    print(f"Found {len(files)} files to upload:")
    for f in files:
        print(f"  - {f.name}")
    print()

    # Upload files to volume (force overwrite if exists)
    print("Uploading files to Modal volume...")
    for file_path in files:
        remote_path = f"/{file_path.name}"
        dpr_data_volume.put_file(str(file_path), remote_path, force=True)
        print(f"Uploaded: {file_path.name}")

    # Commit changes to volume
    dpr_data_volume.commit()

    print()
    print("DPR evaluation data uploaded successfully!")
    print("=" * 80)

    return {"status": "success", "files_uploaded": len(files)}


@app.function(
    image=image,
    volumes={"/dpr_data": dpr_data_volume},
    cpu=2,
    memory=4096,
    timeout=1800,  # 30 min
)
def download_from_huggingface(dataset: str = "all"):
    """Download DPR evaluation datasets from Hugging Face as fallback.

    This function is used when the original DPR downloads fail (HTTP 403 errors).

    Args:
        dataset: Which dataset to download ("nq", "trivia", "webq", "all")

    Returns:
        Dictionary with download results
    """
    import json
    from datasets import load_dataset
    from tqdm import tqdm

    print("=" * 80)
    print("Downloading DPR datasets from Hugging Face")
    print("=" * 80)
    print()

    def convert_nq():
        print("Downloading NQ Open...")
        ds = load_dataset("nq_open", split="validation")
        dpr_data = []
        for ex in tqdm(ds, desc="Converting NQ"):
            dpr_data.append({
                "dataset": "nq_dev_hf",
                "question": ex["question"],
                "answers": ex["answer"],
                "positive_ctxs": [],
                "negative_ctxs": [],
                "hard_negative_ctxs": []
            })

        output = "/dpr_data/biencoder-nq-dev.json"
        with open(output, "w") as f:
            json.dump(dpr_data, f)
        print(f"Saved: {output} ({len(dpr_data)} examples)")
        return len(dpr_data)

    def convert_trivia():
        print("Downloading TriviaQA...")
        ds = load_dataset("trivia_qa", "rc.nocontext", split="validation")
        dpr_data = []
        for ex in tqdm(ds, desc="Converting TriviaQA"):
            answer_data = ex["answer"]
            answers = [answer_data["value"]] + answer_data.get("aliases", [])
            dpr_data.append({
                "dataset": "trivia_dev_hf",
                "question": ex["question"],
                "answers": answers,
                "positive_ctxs": [],
                "negative_ctxs": [],
                "hard_negative_ctxs": []
            })

        output = "/dpr_data/biencoder-trivia-dev.json"
        with open(output, "w") as f:
            json.dump(dpr_data, f)
        print(f"Saved: {output} ({len(dpr_data)} examples)")
        return len(dpr_data)

    def convert_webq():
        print("Downloading Web Questions...")
        ds = load_dataset("web_questions", split="test")
        dpr_data = []
        for ex in tqdm(ds, desc="Converting WebQ"):
            dpr_data.append({
                "dataset": "webq_dev_hf",
                "question": ex["question"],
                "answers": ex["answers"],
                "positive_ctxs": [],
                "negative_ctxs": [],
                "hard_negative_ctxs": []
            })

        output = "/dpr_data/biencoder-webq-dev.json"
        with open(output, "w") as f:
            json.dump(dpr_data, f)
        print(f"Saved: {output} ({len(dpr_data)} examples)")
        return len(dpr_data)

    converters = {
        "nq": convert_nq,
        "trivia": convert_trivia,
        "webq": convert_webq,
    }

    results = {}
    datasets_to_download = ["nq", "trivia", "webq"] if dataset == "all" else [dataset]

    for ds_name in datasets_to_download:
        try:
            print(f"\nProcessing: {ds_name}")
            print("-" * 80)
            count = converters[ds_name]()
            results[ds_name] = {"status": "success", "count": count}
        except Exception as e:
            print(f"Failed to download {ds_name}: {e}")
            results[ds_name] = {"status": "failed", "error": str(e)}

    # Commit volume
    dpr_data_volume.commit()

    print()
    print("=" * 80)
    print("Download complete!")
    print("=" * 80)
    print()
    print("Note: These datasets lack 'positive_ctxs' (gold retrieval contexts).")
    print("  ✓ End-to-end evaluation (E2E) will work")
    print("  ✗ Retrieval-only evaluation will NOT work")

    return results


@app.function(
    image=image,
    volumes={"/data": wiki_dpr_volume},
    cpu=4,
    memory=8192,
    timeout=21600,  # 6 hours for ~70GB download (no_index config)
)
def setup_wiki_dpr_dataset():
    """
    Download and cache wiki_dpr dataset to persistent volume.
    One-time setup, takes ~2-3 hours for ~70GB (161 Arrow files, no_index config), costs ~$1-2.
    """
    import datasets

    print("=" * 80)
    print("SETUP: Downloading wiki_dpr dataset to persistent volume")
    print("=" * 80)
    print("This is a one-time operation that will cache the dataset for future runs.")
    print(f"Dataset size: ~70GB passages + embeddings (161 Arrow files, no pre-built index)")
    print()

    # Load dataset from HuggingFace Hub
    print("Loading wiki_dpr dataset from HuggingFace Hub...")
    start_time = time.time()

    dataset = datasets.load_dataset(
        "facebook/wiki_dpr",
        "psgs_w100.nq.no_index",
        split="train",
        cache_dir="/data",
        trust_remote_code=True,
    )

    elapsed = time.time() - start_time
    print(f"Dataset loaded successfully in {elapsed:.1f} seconds")
    print(f"Total passages: {len(dataset):,}")
    print(f"Dataset cached at: /data/wiki_dpr/")
    print()

    # Commit volume to persist changes
    print("Committing volume changes...")
    wiki_dpr_volume.commit()
    print("Setup complete!")
    print("=" * 80)

    return {"status": "success", "num_passages": len(dataset), "time_seconds": elapsed}


@app.function(
    image=image,
    volumes={
        "/data": wiki_dpr_volume,
        "/indexes": faiss_index_volume,
    },
    cpu=16,
    memory=65536,  # 64GB RAM
    timeout=7200,  # 2 hours
)
def build_faiss_index():
    """
    Build FAISS HNSW index from wiki_dpr dataset.
    One-time setup, takes ~60-90 minutes, costs ~$3-5.
    Requires 64GB RAM to handle 21M × 768-dimensional embeddings.
    """
    import datasets
    import faiss
    import numpy as np
    from pathlib import Path

    print("=" * 80)
    print("SETUP: Building FAISS index from wiki_dpr dataset")
    print("=" * 80)
    print("This is a one-time operation that will build and cache the FAISS index.")
    print("Index type: HNSW (compressed, ~6GB vs 60GB for FlatIP)")
    print()

    # Find Arrow files in the cache directory
    cache_dir = Path("/data")
    arrow_pattern = "facebook___wiki_dpr/psgs_w100.nq.no_index/0.0.0/*/wiki_dpr-train-*.arrow"

    print(f"Searching for Arrow files in {cache_dir}...")
    arrow_files = sorted(cache_dir.glob(arrow_pattern))

    if not arrow_files:
        raise FileNotFoundError(
            f"No Arrow files found! Please run setup_wiki_dpr_dataset first.\n"
            f"Search pattern: {arrow_pattern}\n"
            f"Searched in: {cache_dir}"
        )

    print(f"Found {len(arrow_files)} Arrow files")
    print()

    # Load and concatenate all Arrow files
    print("Loading Arrow files (this will take several minutes)...")
    start_time = time.time()

    datasets_list = []
    for i, arrow_file in enumerate(arrow_files):
        if (i + 1) % 20 == 0:
            print(f"  Loaded {i + 1}/{len(arrow_files)} files...")
        ds = datasets.Dataset.from_file(str(arrow_file))
        datasets_list.append(ds)

    print("Concatenating datasets...")
    indexed_dataset = datasets.concatenate_datasets(datasets_list)
    print(f"Total passages: {len(indexed_dataset):,}")

    # Set format to numpy for efficient embedding extraction
    indexed_dataset.set_format("numpy", columns=["embeddings"], output_all_columns=True)

    load_time = time.time() - start_time
    print(f"Dataset loaded in {load_time:.1f} seconds")
    print()

    # Extract embeddings and build FAISS index
    print("Building FAISS HNSW index...")
    print("Extracting embeddings from dataset...")
    build_start = time.time()

    # Extract embeddings in batches to manage memory
    all_embeddings = []
    batch_size = 10000
    num_batches = (len(indexed_dataset) + batch_size - 1) // batch_size

    for i, batch in enumerate(indexed_dataset.iter(batch_size=batch_size)):
        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{num_batches} batches...")
        all_embeddings.append(batch["embeddings"])

    print("Stacking embeddings...")
    embeddings = np.vstack(all_embeddings)
    print(f"Embeddings shape: {embeddings.shape}")

    # Build HNSW index (compressed, faster search than FlatIP)
    print("Creating FAISS HNSW index...")
    dimension = 768  # DPR embedding dimension
    index = faiss.IndexHNSWFlat(dimension, 128)  # 128 = number of connections per layer

    print("Adding vectors to index...")
    index.add(embeddings.astype('float32'))

    build_time = time.time() - build_start
    print(f"FAISS index built in {build_time:.1f} seconds")
    print()

    # Save index to volume
    index_path = "/indexes/wiki_dpr_hnsw.index"
    print(f"Saving index to {index_path}...")
    faiss.write_index(index, index_path)

    # Commit volume to persist changes
    print("Committing volume changes...")
    faiss_index_volume.commit()

    total_time = time.time() - start_time
    print()
    print("=" * 80)
    print("FAISS index built successfully!")
    print(f"Total time: {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
    print(f"Index size: {len(indexed_dataset):,} vectors × {dimension} dimensions")
    print("=" * 80)

    return {
        "status": "success",
        "num_vectors": len(indexed_dataset),
        "dimension": dimension,
        "load_time_seconds": load_time,
        "build_time_seconds": build_time,
        "total_time_seconds": total_time,
    }


# ============================================================================
# Evaluation Functions
# ============================================================================

def load_questions_and_answers(dataset_name: str, gold_data_mode: str = "qa"):
    """Load evaluation questions and gold answers from volume."""
    import pandas as pd
    import ast

    base_dir = Path("/dpr_data")
    questions_file = base_dir / f"{dataset_name}.questions"

    if gold_data_mode == "qa":
        answers_file = base_dir / f"{dataset_name}.answers_qa"
    else:
        answers_file = base_dir / f"{dataset_name}.pages"

    # Load questions
    with open(questions_file, "r") as f:
        questions = [line.strip() for line in f.readlines()]

    # Load answers
    if gold_data_mode == "qa":
        data = pd.read_csv(answers_file, sep="\t", header=None)
        answers = [ast.literal_eval(answer_list) for answer_list in data[1]]
    else:
        with open(answers_file, "r") as f:
            references = [line.strip() for line in f.readlines()]
        answers = [[ref] for ref in references]

    return questions, answers


def evaluate_batch_retrieval_impl(rag_model, questions: List[str], device, n_docs: int = 5):
    """
    Evaluate retrieval performance for a batch of questions.
    Based on eval_rag.py:83-113.
    """
    import torch

    def strip_title(title):
        if title.startswith('"'):
            title = title[1:]
        if title.endswith('"'):
            title = title[:-1]
        return title

    retriever_input_ids = rag_model.retriever.question_encoder_tokenizer.batch_encode_plus(
        questions,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )["input_ids"].to(device)

    question_enc_outputs = rag_model.rag.question_encoder(retriever_input_ids)
    question_enc_pool_output = question_enc_outputs[0]

    result = rag_model.retriever(
        retriever_input_ids,
        question_enc_pool_output.cpu().detach().to(torch.float32).numpy(),
        prefix=rag_model.rag.generator.config.prefix,
        n_docs=n_docs,
        return_tensors="pt",
    )

    all_docs = rag_model.retriever.index.get_doc_dicts(result.doc_ids)
    provenance_strings = []
    for docs in all_docs:
        provenance = [strip_title(title) for title in docs["title"]]
        provenance_strings.append("\t".join(provenance))

    return provenance_strings


def evaluate_batch_e2e_impl(
    rag_model,
    questions: List[str],
    device,
    num_beams: int = 4,
    min_length: int = 1,
    max_length: int = 50,
):
    """
    Evaluate end-to-end performance (retrieval + generation) for a batch of questions.
    Based on eval_rag.py:116-140.
    """
    import torch

    with torch.no_grad():
        inputs_dict = rag_model.retriever.question_encoder_tokenizer.batch_encode_plus(
            questions, return_tensors="pt", padding=True, truncation=True
        )

        input_ids = inputs_dict.input_ids.to(device)
        attention_mask = inputs_dict.attention_mask.to(device)

        outputs = rag_model.generate(
            input_ids,
            attention_mask=attention_mask,
            num_beams=num_beams,
            min_length=min_length,
            max_length=max_length,
            early_stopping=False,
            num_return_sequences=1,
            bad_words_ids=[[0, 0]],  # BART likes to repeat BOS tokens
        )

        answers = rag_model.retriever.generator_tokenizer.batch_decode(
            outputs, skip_special_tokens=True
        )

    return answers


@app.function(
    image=image,
    volumes={
        "/data": wiki_dpr_volume,
        "/indexes": faiss_index_volume,
        "/models": hf_model_volume,
        "/results": results_volume,
        "/dpr_data": dpr_data_volume,
    },
    cpu=8,
    memory=16384,  # 16GB RAM
    timeout=5400,  # 90 minutes
)
def evaluate_retrieval(
    model_name: str = "facebook/rag-sequence-nq",
    dataset_name: str = "biencoder-nq-dev",
    k: int = 1,
    n_docs: int = 5,
    batch_size: int = 8,
    max_questions: int = None,
):
    """
    Run retrieval evaluation (Precision@k).
    Resources: 16GB RAM, 8 CPU cores
    Runtime: ~15-20 minutes for 6,515 questions
    Cost: ~$0.50 per run
    """
    import torch
    from transformers import RagSequenceForGeneration, RagRetriever
    import faiss
    import datasets
    from tqdm import tqdm

    print("=" * 80)
    print("RETRIEVAL EVALUATION")
    print("=" * 80)
    print(f"Model: {model_name}")
    print(f"Dataset: {dataset_name}")
    print(f"Precision@{k}")
    print(f"Batch size: {batch_size}")
    print()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print()

    # Check FAISS index exists
    print("Checking FAISS index...")
    index_path = "/indexes/wiki_dpr_hnsw.index"
    if not Path(index_path).exists():
        raise FileNotFoundError(
            f"FAISS index not found at {index_path}. "
            "Please run build_faiss_index first."
        )
    print(f"Found FAISS index at {index_path}")
    print()

    # Load wiki_dpr dataset for document retrieval
    print("Loading wiki_dpr dataset...")
    cache_dir = Path("/data")
    arrow_pattern = "facebook___wiki_dpr/psgs_w100.nq.no_index/0.0.0/*/wiki_dpr-train-*.arrow"
    arrow_files = sorted(cache_dir.glob(arrow_pattern))

    if not arrow_files:
        # Dataset not in volume, load from HuggingFace Hub
        indexed_dataset = datasets.load_dataset(
            "facebook/wiki_dpr",
            "psgs_w100.nq.no_index",
            split="train",
            cache_dir="/data",
            trust_remote_code=True,
        )
    else:
        datasets_list = [datasets.Dataset.from_file(str(f)) for f in arrow_files]
        indexed_dataset = datasets.concatenate_datasets(datasets_list)

    print(f"Loaded dataset with {len(indexed_dataset):,} passages")

    # Load FAISS index from file into dataset
    print("Loading FAISS index into dataset...")
    indexed_dataset.load_faiss_index("embeddings", file=index_path)
    indexed_dataset.set_format("numpy", columns=["embeddings"], output_all_columns=True)
    print()

    # Load RAG model with custom FAISS index
    print(f"Loading RAG model: {model_name}...")
    retriever = RagRetriever.from_pretrained(
        model_name,
        indexed_dataset=indexed_dataset,
        index_name="custom",
    )

    model = RagSequenceForGeneration.from_pretrained(
        model_name,
        retriever=retriever,
    )
    model.to(device)
    print("Model loaded successfully")
    print()

    # Load evaluation data
    print("Loading evaluation questions and gold answers...")
    questions, gold_answers = load_questions_and_answers(dataset_name, gold_data_mode="ans")

    if max_questions:
        questions = questions[:max_questions]
        gold_answers = gold_answers[:max_questions]

    print(f"Total questions: {len(questions):,}")
    print()

    # Run evaluation
    print("Running retrieval evaluation...")
    predictions = []

    for i in tqdm(range(0, len(questions), batch_size)):
        batch_questions = questions[i:i + batch_size]
        batch_predictions = evaluate_batch_retrieval_impl(
            model, batch_questions, device, n_docs=n_docs
        )
        predictions.extend(batch_predictions)

    # Calculate Precision@k
    print()
    print("Calculating Precision@k...")
    em = total = 0
    for hypo, reference in zip(predictions, gold_answers):
        hypo_provenance = set(hypo.split("\t")[:k])
        ref_provenance = set(reference[0].split("\t"))
        total += 1
        em += len(hypo_provenance & ref_provenance) / k

    precision = 100.0 * em / total

    # Save results
    results_dir = Path("/results")
    results_dir.mkdir(exist_ok=True)

    predictions_path = results_dir / f"{dataset_name}_retrieval_predictions.txt"
    with open(predictions_path, "w") as f:
        f.write("\n".join(predictions))

    print()
    print("=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"Precision@{k}: {precision:.2f}%")
    print(f"Predictions saved to: {predictions_path}")
    print("=" * 80)

    # Commit results volume
    results_volume.commit()

    return {
        "precision_at_k": precision,
        "k": k,
        "num_questions": len(questions),
        "predictions_path": str(predictions_path),
    }


@app.function(
    image=image,
    volumes={
        "/data": wiki_dpr_volume,
        "/indexes": faiss_index_volume,
        "/models": hf_model_volume,
        "/results": results_volume,
        "/dpr_data": dpr_data_volume,
    },
    gpu="L40S",  # 48GB VRAM, $1.60/hr
    cpu=8,
    memory=65536,  # 64GB RAM (increased from 32GB due to OOM with full dataset)
    timeout=7200,  # 2 hours for full evaluation
)
def evaluate_e2e(
    model_name: str = "facebook/rag-sequence-nq",
    dataset_name: str = "biencoder-nq-dev",
    batch_size: int = 8,
    num_beams: int = 4,
    min_length: int = 1,
    max_length: int = 50,
    max_questions: int = None,
):
    """
    Run end-to-end evaluation (retrieval + generation, EM and F1 metrics).
    Resources: L40S GPU (48GB VRAM), 32GB RAM
    Runtime: ~25-35 minutes for 6,515 questions
    Cost: ~$1.50 per run
    """
    import torch
    from transformers import RagSequenceForGeneration, RagRetriever
    import faiss
    import datasets
    from tqdm import tqdm

    print("=" * 80)
    print("END-TO-END EVALUATION")
    print("=" * 80)
    print(f"Model: {model_name}")
    print(f"Dataset: {dataset_name}")
    print(f"Metrics: Exact Match (EM), F1 Score")
    print(f"Batch size: {batch_size}")
    print(f"Generation params: num_beams={num_beams}, min_length={min_length}, max_length={max_length}")
    print()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print()

    # Check FAISS index exists
    print("Checking FAISS index...")
    index_path = "/indexes/wiki_dpr_hnsw.index"
    if not Path(index_path).exists():
        raise FileNotFoundError(
            f"FAISS index not found at {index_path}. "
            "Please run build_faiss_index first."
        )
    print(f"Found FAISS index at {index_path}")
    print()

    # Load wiki_dpr dataset for document retrieval
    print("Loading wiki_dpr dataset...")
    cache_dir = Path("/data")
    arrow_pattern = "facebook___wiki_dpr/psgs_w100.nq.no_index/0.0.0/*/wiki_dpr-train-*.arrow"
    arrow_files = sorted(cache_dir.glob(arrow_pattern))

    if not arrow_files:
        # Dataset not in volume, load from HuggingFace Hub
        indexed_dataset = datasets.load_dataset(
            "facebook/wiki_dpr",
            "psgs_w100.nq.no_index",
            split="train",
            cache_dir="/data",
            trust_remote_code=True,
        )
    else:
        datasets_list = [datasets.Dataset.from_file(str(f)) for f in arrow_files]
        indexed_dataset = datasets.concatenate_datasets(datasets_list)

    print(f"Loaded dataset with {len(indexed_dataset):,} passages")

    # Load FAISS index from file into dataset
    print("Loading FAISS index into dataset...")
    indexed_dataset.load_faiss_index("embeddings", file=index_path)
    indexed_dataset.set_format("numpy", columns=["embeddings"], output_all_columns=True)
    print()

    # Load RAG model with custom FAISS index
    print(f"Loading RAG model: {model_name}...")
    retriever = RagRetriever.from_pretrained(
        model_name,
        indexed_dataset=indexed_dataset,
        index_name="custom",
    )

    model = RagSequenceForGeneration.from_pretrained(
        model_name,
        retriever=retriever,
    )
    model.to(device)
    print("Model loaded successfully")
    print()

    # Load evaluation data
    print("Loading evaluation questions and gold answers...")
    questions, gold_answers = load_questions_and_answers(dataset_name, gold_data_mode="qa")

    if max_questions:
        questions = questions[:max_questions]
        gold_answers = gold_answers[:max_questions]

    print(f"Total questions: {len(questions):,}")
    print()

    # Run evaluation
    print("Running end-to-end evaluation...")
    start_time = time.time()
    predictions = []

    for i in tqdm(range(0, len(questions), batch_size)):
        batch_questions = questions[i:i + batch_size]
        batch_predictions = evaluate_batch_e2e_impl(
            model,
            batch_questions,
            device,
            num_beams=num_beams,
            min_length=min_length,
            max_length=max_length,
        )
        predictions.extend(batch_predictions)

    eval_time = time.time() - start_time

    # Calculate metrics
    print()
    print("Calculating EM and F1 metrics...")
    f1_total = em_total = 0
    for prediction, ground_truths in zip(predictions, gold_answers):
        em_total += metric_max_over_ground_truths(exact_match_score, prediction, ground_truths)
        f1_total += metric_max_over_ground_truths(f1_score, prediction, ground_truths)

    em = 100.0 * em_total / len(predictions)
    f1 = 100.0 * f1_total / len(predictions)

    # Save results
    results_dir = Path("/results")
    results_dir.mkdir(exist_ok=True)

    predictions_path = results_dir / f"{dataset_name}_e2e_predictions.txt"
    with open(predictions_path, "w") as f:
        f.write("\n".join(predictions))

    metrics_path = results_dir / f"{dataset_name}_e2e_metrics.txt"
    with open(metrics_path, "w") as f:
        f.write(f"Exact Match: {em:.2f}%\n")
        f.write(f"F1 Score: {f1:.2f}%\n")
        f.write(f"Evaluation time: {eval_time:.1f} seconds\n")
        f.write(f"Questions: {len(questions)}\n")

    print()
    print("=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"Exact Match: {em:.2f}%")
    print(f"F1 Score: {f1:.2f}%")
    print(f"Evaluation time: {eval_time:.1f} seconds ({eval_time/60:.1f} minutes)")
    print(f"Predictions saved to: {predictions_path}")
    print(f"Metrics saved to: {metrics_path}")
    print("=" * 80)

    # Commit results volume
    results_volume.commit()

    return {
        "exact_match": em,
        "f1_score": f1,
        "num_questions": len(questions),
        "eval_time_seconds": eval_time,
        "predictions_path": str(predictions_path),
        "metrics_path": str(metrics_path),
    }


# ============================================================================
# Entry Points
# ============================================================================

@app.local_entrypoint()
def setup_all():
    """Run complete one-time setup: upload DPR data, download dataset, and build FAISS index."""
    from pathlib import Path
    import time

    print("Starting complete setup process...")
    print()

    # Step 1: Upload DPR evaluation data
    print("Step 1/3: Uploading DPR evaluation data...")
    local_data_dir = Path("local/data/dpr_data")

    if not local_data_dir.exists():
        raise FileNotFoundError(
            f"Local DPR data directory not found: {local_data_dir}\n"
            "Please ensure you have the evaluation data in local/data/dpr_data/"
        )

    files = [f for f in local_data_dir.glob("*") if f.is_file()]
    print(f"Uploading {len(files)} DPR data files to Modal volume...")
    with dpr_data_volume.batch_upload() as batch:
        for file_path in files:
            remote_path = f"/{file_path.name}"
            batch.put_file(str(file_path), remote_path)
            print(f"  Uploaded: {file_path.name}")

    print("DPR data upload complete!")
    print("Waiting for volume to finalize...")
    time.sleep(2)  # Give volume time to finalize
    print()

    # Step 2: Download wiki_dpr dataset
    print("Step 2/3: Downloading wiki_dpr dataset...")
    print("This will take 2-3 hours (~70GB, 161 Arrow files, no_index config)...")
    dataset_result = setup_wiki_dpr_dataset.remote()
    print(f"Dataset setup complete: {dataset_result}")
    print()

    # Step 3: Build FAISS index
    print("Step 3/3: Building FAISS index...")
    print("This will take 60-90 minutes on a 64GB instance...")
    index_result = build_faiss_index.remote()
    print(f"Index build complete: {index_result}")
    print()

    print("=" * 80)
    print("SETUP COMPLETE!")
    print("You can now run evaluations using run_retrieval or run_e2e")
    print("=" * 80)


@app.local_entrypoint()
def setup_dataset():
    """Step 2 only: Download wiki_dpr dataset."""
    print("Downloading wiki_dpr dataset...")
    print("This will take 2-3 hours (~70GB, 161 Arrow files, no_index config)...")
    dataset_result = setup_wiki_dpr_dataset.remote()
    print(f"Dataset setup complete: {dataset_result}")


@app.local_entrypoint()
def setup_index():
    """Step 3 only: Build FAISS index."""
    print("Building FAISS index...")
    print("This will take 60-90 minutes on a 64GB instance...")
    index_result = build_faiss_index.remote()
    print(f"Index build complete: {index_result}")


@app.local_entrypoint()
def run_retrieval(
    model: str = "facebook/rag-sequence-nq",
    dataset: str = "biencoder-nq-dev",
    k: int = 1,
    n_docs: int = 5,
    batch_size: int = 8,
    max_questions: int = None,
):
    """Run retrieval evaluation."""
    result = evaluate_retrieval.remote(
        model_name=model,
        dataset_name=dataset,
        k=k,
        n_docs=n_docs,
        batch_size=batch_size,
        max_questions=max_questions,
    )
    print()
    print("Evaluation complete!")
    print(f"Results: {result}")
    return result


@app.local_entrypoint()
def run_e2e(
    model: str = "facebook/rag-sequence-nq",
    dataset: str = "biencoder-nq-dev",
    batch_size: int = 8,
    num_beams: int = 4,
    max_questions: int = None,
):
    """Run end-to-end evaluation (recommended)."""
    result = evaluate_e2e.remote(
        model_name=model,
        dataset_name=dataset,
        batch_size=batch_size,
        num_beams=num_beams,
        max_questions=max_questions,
    )
    print()
    print("Evaluation complete!")
    print(f"Results: {result}")
    return result


if __name__ == "__main__":
    # If running as script, show usage
    print(__doc__)
