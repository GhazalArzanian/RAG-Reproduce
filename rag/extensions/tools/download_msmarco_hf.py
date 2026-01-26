#!/usr/bin/env python3
"""
Download MS-MARCO dataset via HuggingFace datasets.

This bypasses the Azure blob storage access issues by using HuggingFace's
hosted copy of MS-MARCO.

Usage:
    python download_msmarco_hf.py --output-dir data/msmarco --num-samples 5000
"""

import argparse
from pathlib import Path
import json


def download_msmarco(output_dir: Path, num_train_samples: int = 5000, num_dev_samples: int = 500):
    """Download MS-MARCO v2.1 from HuggingFace."""
    from datasets import load_dataset

    print("=" * 80)
    print("DOWNLOADING MS-MARCO FROM HUGGINGFACE")
    print("=" * 80)
    print()

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load MS-MARCO v2.1
    print(f"Loading MS-MARCO v2.1 train set (first {num_train_samples} samples)...")
    try:
        train_dataset = load_dataset("ms_marco", "v2.1", split=f"train[:{num_train_samples}]")
        print(f"  ✓ Loaded {len(train_dataset)} training samples")
    except Exception as e:
        print(f"  ❌ Error loading train set: {e}")
        print()
        print("Trying alternative dataset name...")
        train_dataset = load_dataset("microsoft/ms_marco", "v2.1", split=f"train[:{num_train_samples}]")
        print(f"  ✓ Loaded {len(train_dataset)} training samples")

    print(f"Loading MS-MARCO v2.1 dev set (first {num_dev_samples} samples)...")
    dev_dataset = load_dataset("ms_marco", "v2.1", split=f"validation[:{num_dev_samples}]")
    print(f"  ✓ Loaded {len(dev_dataset)} dev samples")
    print()

    # Save datasets to disk
    print("Saving datasets to disk...")
    train_path = output_dir / "train"
    dev_path = output_dir / "dev"

    train_dataset.save_to_disk(str(train_path))
    dev_dataset.save_to_disk(str(dev_path))
    print(f"  ✓ Saved train to {train_path}")
    print(f"  ✓ Saved dev to {dev_path}")
    print()

    # Convert to RAG format (.source/.target files)
    print("Converting to RAG format...")
    convert_to_rag_format(train_dataset, output_dir / "train.source", output_dir / "train.target")
    convert_to_rag_format(dev_dataset, output_dir / "dev.source", output_dir / "dev.target")
    print()

    # Create stats
    stats = {
        "train_samples": len(train_dataset),
        "dev_samples": len(dev_dataset),
        "format": "MS-MARCO v2.1 (via HuggingFace)",
        "output_dir": str(output_dir),
    }

    stats_path = output_dir / "dataset_info.json"
    stats_path.write_text(json.dumps(stats, indent=2))
    print(f"✓ Saved dataset info to {stats_path}")
    print()

    print("=" * 80)
    print("DOWNLOAD COMPLETE!")
    print("=" * 80)
    print()
    print(f"Files created:")
    print(f"  - {output_dir}/train.source  ({stats['train_samples']} questions)")
    print(f"  - {output_dir}/train.target  ({stats['train_samples']} answers)")
    print(f"  - {output_dir}/dev.source    ({stats['dev_samples']} questions)")
    print(f"  - {output_dir}/dev.target    ({stats['dev_samples']} answers)")
    print()

    return stats


def convert_to_rag_format(dataset, source_file: Path, target_file: Path):
    """Convert HuggingFace dataset to RAG format (.source/.target)."""

    sources = []
    targets = []

    for example in dataset:
        # MS-MARCO format: {query, passages, answers, wellFormedAnswers}
        query = example.get("query", "")
        answers = example.get("wellFormedAnswers", example.get("answers", []))

        if not query or not answers:
            continue

        # Use first well-formed answer
        answer = answers[0] if isinstance(answers, list) else answers

        sources.append(query)
        targets.append(answer)

    # Write files
    source_file.write_text("\n".join(sources))
    target_file.write_text("\n".join(targets))

    print(f"  ✓ Created {source_file.name} ({len(sources)} questions)")
    print(f"  ✓ Created {target_file.name} ({len(targets)} answers)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download MS-MARCO via HuggingFace")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/msmarco"),
        help="Output directory for MS-MARCO data",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=5000,
        help="Number of training samples to download (default: 5000)",
    )
    parser.add_argument(
        "--dev-samples",
        type=int,
        default=500,
        help="Number of dev samples to download (default: 500)",
    )

    args = parser.parse_args()

    try:
        stats = download_msmarco(args.output_dir, args.num_samples, args.dev_samples)
        print("Success!")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
        exit(1)
