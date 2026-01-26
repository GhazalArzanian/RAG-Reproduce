#!/usr/bin/env python3
"""
RAG evaluation script optimized for local execution with dataset subset.
Uses only a portion of the wiki_dpr dataset to reduce memory requirements.
"""
import sys
import os
import argparse

from pathlib import Path

# Add repo root to path for eval_rag import
ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

# Import everything from eval_rag
from eval_rag import *
from datasets import Dataset, concatenate_datasets
import faiss

# Configuration
DEFAULT_NUM_ARROW_FILES = 10  # Use only 10 of 161 files (~1.3M passages instead of 21M)
NUM_ARROW_FILES = int(os.environ.get("WIKI_DPR_NUM_FILES", DEFAULT_NUM_ARROW_FILES))


def load_subset_dataset(cache_dir, num_files=NUM_ARROW_FILES):
    """Load a subset of wiki_dpr dataset for local testing."""
    # Dynamically find the wiki_dpr dataset directory
    # The path structure is: wiki_dpr/psgs_w100.nq.exact-[hash]/0.0.0/[hash]/
    cache_path = Path(cache_dir)

    # Search for wiki_dpr directory
    patterns = [
        "wiki_dpr/*psgs_w100.nq.exact-*/0.0.0/*",
        "wiki_dpr/*psgs_w100.nq.compressed-*/0.0.0/*",
        "wiki_dpr/*psgs_w100.nq.no_index-*/0.0.0/*",
    ]
    wiki_dpr_dirs = []
    for pattern in patterns:
        wiki_dpr_dirs.extend(cache_path.glob(pattern))
    wiki_dpr_dirs = sorted(set(wiki_dpr_dirs))

    if not wiki_dpr_dirs:
        raise FileNotFoundError(
            f"wiki_dpr dataset not found in {cache_dir}. "
            f"Set HF_DATASETS_CACHE or run ./extensions/local/download/download_wiki_dpr.sh."
        )

    # Use the first (should be only) match
    arrow_dir = wiki_dpr_dirs[0]
    logger.info(f"Found wiki_dpr dataset at: {arrow_dir}")

    all_arrow_files = sorted(arrow_dir.glob("wiki_dpr-train-*.arrow"))
    if all_arrow_files:
        arrow_files = all_arrow_files[:num_files]
        total_files = len(all_arrow_files)
    else:
        dummy_file = arrow_dir / "wiki_dpr-train.arrow"
        if dummy_file.exists():
            arrow_files = [dummy_file]
            total_files = 1
        else:
            raise FileNotFoundError(f"No Arrow files found in {arrow_dir}")

    logger.info(f"Loading subset: {len(arrow_files)}/{total_files} files")

    # Load files with memory mapping
    datasets_list = []
    for i, arrow_file in enumerate(arrow_files):
        logger.info(f"  Loading file {i+1}/{len(arrow_files)}: {arrow_file.name}")
        ds = Dataset.from_file(str(arrow_file))
        datasets_list.append(ds)

    # Concatenate creates a view without copying data
    logger.info("Creating concatenated view...")
    indexed_dataset = concatenate_datasets(datasets_list)

    # Set format for embeddings
    indexed_dataset.set_format("numpy", columns=["embeddings"], output_all_columns=True)

    logger.info(f"Dataset ready: {len(indexed_dataset):,} passages")
    return indexed_dataset


def main_with_subset(args):
    """Modified main function that uses dataset subset."""
    from transformers import (
        RagTokenForGeneration,
        RagSequenceForGeneration,
        RagRetriever,
        BartForConditionalGeneration,
    )

    def predictions_exist_and_nonempty(path):
        if not os.path.exists(path):
            return False
        if os.path.getsize(path) == 0:
            return False
        with open(path, "r") as preds_file:
            for line in preds_file:
                if line.strip():
                    return True
        return False

    model_kwargs = {}
    if args.model_type is None:
        args.model_type = infer_model_type(args.model_name_or_path)
        assert args.model_type is not None

    if args.model_type.startswith("rag"):
        model_class = RagTokenForGeneration if args.model_type == "rag_token" else RagSequenceForGeneration
        model_kwargs["n_docs"] = args.n_docs
    else:
        model_class = BartForConditionalGeneration

    checkpoints = (
        [f.path for f in os.scandir(args.model_name_or_path) if f.is_dir()]
        if args.eval_all_checkpoints
        else [args.model_name_or_path]
    )

    logger.info("=" * 80)
    logger.info("SUBSET EVALUATION MODE - Using reduced dataset for local testing")
    logger.info("=" * 80)
    logger.info("Evaluate the following checkpoints: %s", checkpoints)

    score_fn = get_scores if args.eval_mode == "e2e" else get_precision_at_k
    evaluate_batch_fn = evaluate_batch_e2e if args.eval_mode == "e2e" else evaluate_batch_retrieval

    for checkpoint in checkpoints:
        if predictions_exist_and_nonempty(args.predictions_path) and (not args.recalculate):
            logger.info("Calculating metrics based on an existing predictions file: {}".format(args.predictions_path))
            score_fn(args, args.predictions_path, args.gold_data_path)
            continue
        if os.path.exists(args.predictions_path) and (not args.recalculate):
            logger.info("Existing predictions file is empty; regenerating: {}".format(args.predictions_path))

        logger.info("***** Running evaluation for {} *****".format(checkpoint))
        logger.info("  Eval mode = %s", args.eval_mode)
        logger.info("  Batch size = %d", args.eval_batch_size)
        logger.info("  Predictions will be stored under {}".format(args.predictions_path))

        if args.model_type.startswith("rag"):
            # Load subset dataset
            # Priority: CLI arg > environment variable > default relative path
            cache_dir = (
                getattr(args, 'cache_dir', None) or
                os.environ.get("HF_DATASETS_CACHE") or
                str(ROOT_DIR / "extensions" / "local" / "datasets_cache")
            )

            logger.info(f"Loading dataset subset from: {cache_dir}")
            indexed_dataset = load_subset_dataset(cache_dir, num_files=NUM_ARROW_FILES)

            # Build FAISS index
            logger.info("Building FAISS index (this will take a few minutes for subset)...")
            start_time = time.time()
            indexed_dataset.add_faiss_index("embeddings", metric_type=faiss.METRIC_INNER_PRODUCT)
            elapsed = time.time() - start_time
            logger.info(f"FAISS index built successfully in {elapsed:.1f} seconds")

            # Create retriever with the dataset
            logger.info("Creating retriever with subset dataset...")
            retriever = RagRetriever.from_pretrained(
                checkpoint,
                indexed_dataset=indexed_dataset,
                **model_kwargs
            )

            model = model_class.from_pretrained(checkpoint, retriever=retriever, **model_kwargs)
        else:
            model = model_class.from_pretrained(checkpoint, **model_kwargs)

        model.to(args.device)

        logger.info("Starting evaluation...")
        with open(args.evaluation_set, "r") as eval_file, open(args.predictions_path, "w") as preds_file:
            questions = []
            for line in tqdm(eval_file):
                questions.append(line.strip())
                if len(questions) == args.eval_batch_size:
                    answers = evaluate_batch_fn(args, model, questions)
                    preds_file.write("\n".join(answers) + "\n")
                    preds_file.flush()
                    questions = []
            if len(questions) > 0:
                answers = evaluate_batch_fn(args, model, questions)
                preds_file.write("\n".join(answers))
                preds_file.flush()

        logger.info("Evaluation complete! Calculating metrics...")
        score_fn(args, args.predictions_path, args.gold_data_path)
        logger.info("=" * 80)


if __name__ == "__main__":
    import time
    args = get_args()
    main_with_subset(args)
