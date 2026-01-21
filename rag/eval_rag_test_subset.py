#!/usr/bin/env python3
"""
Simplified evaluation script that uses local dataset files directly via HuggingFace datasets.
This avoids loading the entire dataset into memory.
"""
import sys
import os

# Add the directory containing eval_rag to the path
sys.path.insert(0, os.path.dirname(__file__))

# Import everything from eval_rag
from eval_rag import *
from datasets import load_dataset
import faiss

def main_with_local_dataset(args):
    """Modified main function that uses local dataset via HF datasets library."""
    from transformers import (
        RagTokenForGeneration,
        RagSequenceForGeneration,
        RagRetriever,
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
            # Load dataset directly from local Arrow files using memory mapping
            cache_dir = os.environ.get("HF_DATASETS_CACHE", os.path.expanduser("~/.cache/huggingface/datasets"))
            arrow_dir = os.path.join(
                cache_dir,
                "wiki_dpr/psgs_w100.nq.exact-2ac68f9d64417cf4/0.0.0/"
                "66fd9b80f51375c02cd9010050e781ed3e8f759e868f690c31b2686a7a0eeb5c"
            )

            logger.info(f"Loading dataset from Arrow files in: {arrow_dir}")

            # Use Dataset.from_file to load Arrow files with memory mapping
            # This doesn't load the full dataset into memory
            from pathlib import Path
            arrow_files = sorted(Path(arrow_dir).glob("wiki_dpr-train-*.arrow"))

            if not arrow_files:
                raise FileNotFoundError(f"No Arrow files found in {arrow_dir}")

            logger.info(f"Found {len(arrow_files)} Arrow files")

            # Load the first file to get the schema, then use from_file with concatenate
            from datasets import Dataset, concatenate_datasets

            # Use memory mapping by loading files individually without reading into memory
            logger.info("Loading dataset with memory mapping (this may take a moment)...")
            datasets_list = []
            for i, arrow_file in enumerate(arrow_files):
                if i % 40 == 0 and i > 0:
                    logger.info(f"  Memory-mapped {i}/{len(arrow_files)} files...")
                # from_file uses memory mapping by default
                ds = Dataset.from_file(str(arrow_file))
                datasets_list.append(ds)

            # Concatenate creates a view without copying data
            logger.info("Creating concatenated view...")
            indexed_dataset = concatenate_datasets(datasets_list)

            # Set format for embeddings
            indexed_dataset.set_format("numpy", columns=["embeddings"], output_all_columns=True)

            logger.info(f"Dataset ready: {len(indexed_dataset)} passages")

            # Add FAISS index to the dataset
            # The pre-built FAISS index is missing, so we build it from embeddings
            logger.info("Building FAISS index from embeddings (this will take several minutes)...")
            logger.info("This is a one-time operation - the index will be reused for subsequent runs")
            indexed_dataset.add_faiss_index("embeddings", metric_type=faiss.METRIC_INNER_PRODUCT)
            logger.info("FAISS index built successfully")

            # Create retriever with the dataset
            logger.info("Creating retriever with local dataset...")
            retriever = RagRetriever.from_pretrained(
                checkpoint,
                indexed_dataset=indexed_dataset,
                **model_kwargs
            )

            model = model_class.from_pretrained(checkpoint, retriever=retriever, **model_kwargs)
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
    main_with_local_dataset(args)
