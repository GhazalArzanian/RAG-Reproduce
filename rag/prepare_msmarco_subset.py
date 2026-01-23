#!/usr/bin/env python3
"""Prepare minimal MS-MARCO subset for cost-efficient LoRA finetuning.

This script creates a small but representative subset of MS-MARCO data
for finetuning RAG models with limited compute budget.

Usage:
    # Download MS-MARCO first:
    wget https://msmarco.blob.core.windows.net/msmarco/train_v2.1.json.gz
    wget https://msmarco.blob.core.windows.net/msmarco/dev_v2.1.json.gz
    gunzip *.json.gz

    # Then run:
    python prepare_msmarco_subset.py \
        --train-path data/msmarco_train.json \
        --dev-path data/msmarco_dev.json \
        --output-dir data/msmarco_subset \
        --train-samples 5000
"""

import json
import argparse
import random
from pathlib import Path
from typing import List, Dict


def load_msmarco_data(path: Path) -> List[Dict]:
    """Load MS-MARCO data from JSON file.

    MS-MARCO format:
    {
        "query_id": {
            "query": "question text",
            "passages": [...],
            "answers": [...],
            "wellFormedAnswers": [...]
        }
    }

    Args:
        path: Path to MS-MARCO JSON file

    Returns:
        List of examples
    """
    print(f"Loading data from {path}...")

    with open(path) as f:
        data = json.load(f)

    # Convert dict to list
    examples = []
    for query_id, example in data.items():
        example["query_id"] = query_id
        examples.append(example)

    print(f"  Loaded {len(examples)} examples")
    return examples


def filter_valid_examples(examples: List[Dict]) -> List[Dict]:
    """Filter examples with well-formed answers.

    Args:
        examples: List of MS-MARCO examples

    Returns:
        Filtered list
    """
    valid = []

    for ex in examples:
        # Must have well-formed answer
        if not ex.get("wellFormedAnswers"):
            continue

        # Answer must not be empty
        answers = ex["wellFormedAnswers"]
        if not any(a.strip() for a in answers):
            continue

        # Query must not be empty
        if not ex.get("query", "").strip():
            continue

        valid.append(ex)

    print(f"  {len(valid)}/{len(examples)} examples have valid answers")
    return valid


def create_rag_format(examples: List[Dict], output_dir: Path, split: str):
    """Create RAG training format files.

    RAG expects:
    - {split}.source: One question per line
    - {split}.target: One answer per line

    Args:
        examples: List of examples to write
        output_dir: Output directory
        split: Split name (train/val/test)
    """
    source_file = output_dir / f"{split}.source"
    target_file = output_dir / f"{split}.target"

    with open(source_file, "w") as src, open(target_file, "w") as tgt:
        for ex in examples:
            query = ex["query"].strip()
            # Use first well-formed answer
            answer = ex["wellFormedAnswers"][0].strip()

            src.write(query + "\n")
            tgt.write(answer + "\n")

    print(f"  Created {split} files ({len(examples)} examples)")
    print(f"    {source_file}")
    print(f"    {target_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare MS-MARCO subset for LoRA finetuning"
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        required=True,
        help="Path to MS-MARCO train JSON"
    )
    parser.add_argument(
        "--dev-path",
        type=Path,
        required=True,
        help="Path to MS-MARCO dev JSON"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for subset files"
    )
    parser.add_argument(
        "--train-samples",
        type=int,
        default=5000,
        help="Number of training samples (default: 5000)"
    )
    parser.add_argument(
        "--dev-samples",
        type=int,
        default=1000,
        help="Number of dev/test samples (default: 1000)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    args = parser.parse_args()

    # Set random seed
    random.seed(args.seed)

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("MS-MARCO Subset Preparation")
    print("=" * 70)
    print(f"Train samples: {args.train_samples}")
    print(f"Dev samples: {args.dev_samples}")
    print(f"Output: {args.output_dir}")
    print("")

    # Load and filter training data
    print("Processing training data...")
    train_data = load_msmarco_data(args.train_path)
    train_valid = filter_valid_examples(train_data)

    if len(train_valid) < args.train_samples:
        print(f"Warning: Only {len(train_valid)} valid examples, "
              f"requested {args.train_samples}")
        train_samples = train_valid
    else:
        train_samples = random.sample(train_valid, args.train_samples)

    create_rag_format(train_samples, args.output_dir, "train")
    print("")

    # Load and filter dev data
    print("Processing dev data...")
    dev_data = load_msmarco_data(args.dev_path)
    dev_valid = filter_valid_examples(dev_data)

    if len(dev_valid) < args.dev_samples:
        print(f"Warning: Only {len(dev_valid)} valid examples, "
              f"requested {args.dev_samples}")
        dev_samples = dev_valid
    else:
        dev_samples = random.sample(dev_valid, args.dev_samples)

    # Use same for val and test
    create_rag_format(dev_samples, args.output_dir, "val")
    create_rag_format(dev_samples, args.output_dir, "test")
    print("")

    # Save metadata
    metadata = {
        "train_samples": len(train_samples),
        "dev_samples": len(dev_samples),
        "test_samples": len(dev_samples),
        "seed": args.seed,
        "source_files": {
            "train": str(args.train_path),
            "dev": str(args.dev_path)
        }
    }

    metadata_file = args.output_dir / "metadata.json"
    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Metadata saved to: {metadata_file}")
    print("")

    # Print sample
    print("Sample examples:")
    print("-" * 70)
    for i in range(min(3, len(train_samples))):
        ex = train_samples[i]
        print(f"Q: {ex['query']}")
        print(f"A: {ex['wellFormedAnswers'][0]}")
        print("-" * 70)

    print("")
    print("✓ Subset preparation complete!")
    print(f"  Files ready in: {args.output_dir}")
    print("")
    print("Next steps:")
    print(f"  1. Review files in {args.output_dir}")
    print("  2. Upload to Modal: modal run modal_lora_finetune.py::upload_training_data")
    print("  3. Start training: modal run modal_lora_finetune.py::finetune_rag_lora")

    return 0


if __name__ == "__main__":
    exit(main())
