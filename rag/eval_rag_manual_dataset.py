#!/usr/bin/env python3
"""
Modified eval_rag.py that manually loads the wiki_dpr dataset to bypass cache issues.
"""
import sys
import os

# Add the directory containing eval_rag to the path
sys.path.insert(0, os.path.dirname(__file__))

# Import everything from eval_rag
from eval_rag import *
from datasets import Dataset
import pyarrow as pa
from pathlib import Path


def load_wiki_dpr_manually(cache_dir, with_embeddings=True):
    """Load wiki_dpr dataset manually from arrow files."""
    arrow_dir = Path(cache_dir) / "wiki_dpr/psgs_w100.nq.exact-2ac68f9d64417cf4/0.0.0/66fd9b80f51375c02cd9010050e781ed3e8f759e868f690c31b2686a7a0eeb5c"

    if not arrow_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {arrow_dir}")

    arrow_files = sorted(arrow_dir.glob("wiki_dpr-train-*.arrow"))
    if not arrow_files:
        raise FileNotFoundError(f"No arrow files found in {arrow_dir}")

    logger.info(f"Loading dataset from {len(arrow_files)} arrow files...")

    # Load all arrow files
    tables = []
    for i, arrow_file in enumerate(arrow_files):
        if i % 20 == 0:
            logger.info(f"  Loading file {i+1}/{len(arrow_files)}...")
        with pa.memory_map(str(arrow_file), 'r') as source:
            reader = pa.ipc.open_stream(source)
            tables.append(reader.read_all())

    # Concatenate all tables
    logger.info("Concatenating tables...")
    full_table = pa.concat_tables(tables)

    # Convert to HuggingFace Dataset
    dataset = Dataset(full_table)

    if with_embeddings:
        dataset.set_format("numpy", columns=["embeddings"], output_all_columns=True)

    logger.info(f"Dataset loaded: {len(dataset)} passages")
    return dataset


def main_with_manual_dataset(args):
    """Modified main function that loads dataset manually."""
    # Import necessary classes
    from transformers import (
        RagTokenForGeneration,
        RagSequenceForGeneration,
        RagRetriever,
        RagTokenizer,
        BartForConditionalGeneration,
    )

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

    logger.info("Evaluate the following checkpoints: %s", checkpoints)

    score_fn = get_scores if args.eval_mode == "e2e" else get_precision_at_k
    evaluate_batch_fn = evaluate_batch_e2e if args.eval_mode == "e2e" else evaluate_batch_retrieval

    for checkpoint in checkpoints:
        if os.path.exists(args.predictions_path) and (not args.recalculate):
            logger.info("Calculating metrics based on an existing predictions file: {}".format(args.predictions_path))
            score_fn(args, args.predictions_path, args.gold_data_path)
            continue

        logger.info("***** Running evaluation for {} *****".format(checkpoint))
        logger.info("  Batch size = %d", args.eval_batch_size)
        logger.info("  Predictions will be stored under {}".format(args.predictions_path))

        if args.model_type.startswith("rag"):
            # Manually load the dataset
            cache_dir = os.environ.get("HF_DATASETS_CACHE", os.path.expanduser("~/.cache/huggingface/datasets"))
            logger.info(f"Manually loading dataset from {cache_dir}...")

            # Load dataset with embeddings for exact search
            indexed_dataset = load_wiki_dpr_manually(cache_dir, with_embeddings=True)

            # Create retriever with the manually loaded dataset
            logger.info("Creating retriever with manually loaded dataset...")
            retriever = RagRetriever.from_pretrained(
                checkpoint,
                indexed_dataset=indexed_dataset,
                **model_kwargs
            )

            model = model_class.from_pretrained(checkpoint, retriever=retriever, **model_kwargs)

            # Note: init_retrieval() is called automatically when indexed_dataset is provided
        else:
            model = model_class.from_pretrained(checkpoint, **model_kwargs)

        model.to(args.device)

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

        score_fn(args, args.predictions_path, args.gold_data_path)


if __name__ == "__main__":
    args = get_args()
    main_with_manual_dataset(args)
