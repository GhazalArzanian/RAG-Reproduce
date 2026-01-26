#!/usr/bin/env python3
"""Download DPR evaluation datasets from Hugging Face as fallback.

This script downloads datasets from Hugging Face and converts them to
DPR evaluation format when the original DPR downloads fail.

Usage:
    python download_from_huggingface.py --dataset nq --output_dir extensions/local/data/dpr_data
    python download_from_huggingface.py --dataset trivia --output_dir extensions/local/data/dpr_data
    python download_from_huggingface.py --dataset webq --output_dir extensions/local/data/dpr_data
"""

import argparse
import json
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm


def convert_nq_open(output_dir: Path):
    """Download and convert NQ Open dataset from Hugging Face."""
    print("Downloading NQ Open from Hugging Face...")

    # Load from HuggingFace
    ds = load_dataset("nq_open", split="validation")

    print(f"Loaded {len(ds)} examples")

    # Convert to DPR format
    dpr_data = []
    for example in tqdm(ds, desc="Converting"):
        dpr_entry = {
            "dataset": "nq_dev_hf",
            "question": example["question"],
            "answers": example["answer"],  # Already a list
            "positive_ctxs": [],  # Not available from HF
            "negative_ctxs": [],
            "hard_negative_ctxs": []
        }
        dpr_data.append(dpr_entry)

    # Save
    output_file = output_dir / "biencoder-nq-dev.json"
    with open(output_file, "w") as f:
        json.dump(dpr_data, f, indent=2)

    print(f"Saved: {output_file}")
    return output_file


def convert_trivia_qa(output_dir: Path):
    """Download and convert TriviaQA dataset from Hugging Face."""
    print("Downloading TriviaQA from Hugging Face...")

    # Load from HuggingFace (rc.nocontext = questions only, no context)
    ds = load_dataset("trivia_qa", "rc.nocontext", split="validation")

    print(f"Loaded {len(ds)} examples")

    # Convert to DPR format
    dpr_data = []
    for example in tqdm(ds, desc="Converting"):
        # Extract answer aliases
        answer_data = example["answer"]
        answers = [answer_data["value"]] + answer_data.get("aliases", [])

        dpr_entry = {
            "dataset": "trivia_dev_hf",
            "question": example["question"],
            "answers": answers,
            "positive_ctxs": [],  # Not available from HF
            "negative_ctxs": [],
            "hard_negative_ctxs": []
        }
        dpr_data.append(dpr_entry)

    # Save
    output_file = output_dir / "biencoder-trivia-dev.json"
    with open(output_file, "w") as f:
        json.dump(dpr_data, f, indent=2)

    print(f"Saved: {output_file}")
    return output_file


def convert_web_questions(output_dir: Path):
    """Download and convert Web Questions dataset from Hugging Face."""
    print("Downloading Web Questions from Hugging Face...")

    # Load from HuggingFace (only has train and test, use test as dev)
    ds = load_dataset("web_questions", split="test")

    print(f"Loaded {len(ds)} examples")

    # Convert to DPR format
    dpr_data = []
    for example in tqdm(ds, desc="Converting"):
        dpr_entry = {
            "dataset": "webq_dev_hf",
            "question": example["question"],
            "answers": example["answers"],  # Already a list
            "positive_ctxs": [],  # Not available from HF
            "negative_ctxs": [],
            "hard_negative_ctxs": []
        }
        dpr_data.append(dpr_entry)

    # Save
    output_file = output_dir / "biencoder-webq-dev.json"
    with open(output_file, "w") as f:
        json.dump(dpr_data, f, indent=2)

    print(f"Saved: {output_file}")
    return output_file


def main():
    parser = argparse.ArgumentParser(
        description="Download DPR evaluation datasets from Hugging Face"
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["nq", "trivia", "webq", "all"],
        help="Dataset to download"
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("extensions/local/data/dpr_data"),
        help="Output directory for converted datasets"
    )
    args = parser.parse_args()

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Downloading DPR Datasets from Hugging Face")
    print("=" * 70)
    print()

    converters = {
        "nq": convert_nq_open,
        "trivia": convert_trivia_qa,
        "webq": convert_web_questions,
    }

    if args.dataset == "all":
        datasets_to_convert = ["nq", "trivia", "webq"]
    else:
        datasets_to_convert = [args.dataset]

    for dataset in datasets_to_convert:
        print()
        print(f"Processing: {dataset}")
        print("-" * 70)
        try:
            output_file = converters[dataset](args.output_dir)
            print(f"✓ Success: {output_file}")
        except Exception as e:
            print(f"✗ Failed: {e}")
            import traceback
            traceback.print_exc()
        print()

    print("=" * 70)
    print("Download complete!")
    print("=" * 70)
    print()
    print("Note: These datasets lack 'positive_ctxs' (gold retrieval contexts).")
    print("This means:")
    print("  ✓ End-to-end evaluation (E2E) will work")
    print("  ✗ Retrieval-only evaluation will NOT work (needs positive_ctxs)")
    print()
    print("For full reproduction, you may need to obtain the original DPR files.")


if __name__ == "__main__":
    main()
