#!/usr/bin/env python3
"""
Split MS-MARCO data into train/val/test for RAG finetuning.

Usage:
    python split_msmarco_data.py --input-dir data/msmarco --output-dir data/msmarco_split
"""

import argparse
from pathlib import Path
import random


def split_data(input_dir: Path, output_dir: Path, train_ratio=0.7, val_ratio=0.15):
    """Split MS-MARCO data into train/val/test."""

    print("=" * 80)
    print("SPLITTING MS-MARCO DATA FOR RAG FINETUNING")
    print("=" * 80)
    print()

    # Load data
    train_source = (input_dir / "train.source").read_text().strip().split("\n")
    train_target = (input_dir / "train.target").read_text().strip().split("\n")

    assert len(train_source) == len(train_target), "Source/target mismatch!"

    # Combine and shuffle
    data = list(zip(train_source, train_target))
    random.seed(42)
    random.shuffle(data)

    # Split
    n = len(data)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_data = data[:n_train]
    val_data = data[n_train : n_train + n_val]
    test_data = data[n_train + n_val :]

    print(f"Total samples: {n}")
    print(f"  Train: {len(train_data)} ({train_ratio*100:.0f}%)")
    print(f"  Val:   {len(val_data)} ({val_ratio*100:.0f}%)")
    print(f"  Test:  {len(test_data)} ({(1-train_ratio-val_ratio)*100:.0f}%)")
    print()

    # Save splits
    output_dir.mkdir(parents=True, exist_ok=True)

    def save_split(split_data, prefix):
        sources = [s for s, t in split_data]
        targets = [t for s, t in split_data]

        (output_dir / f"{prefix}.source").write_text("\n".join(sources))
        (output_dir / f"{prefix}.target").write_text("\n".join(targets))

        print(f"  ✓ Saved {prefix}.source ({len(sources)} samples)")
        print(f"  ✓ Saved {prefix}.target ({len(targets)} samples)")

    save_split(train_data, "train")
    save_split(val_data, "val")
    save_split(test_data, "test")

    print()
    print("=" * 80)
    print("SPLIT COMPLETE!")
    print("=" * 80)
    print()
    print(f"Files created in {output_dir}/:")
    print(f"  - train.source, train.target ({len(train_data)} samples)")
    print(f"  - val.source, val.target ({len(val_data)} samples)")
    print(f"  - test.source, test.target ({len(test_data)} samples)")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split MS-MARCO data")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/msmarco"),
        help="Input directory with train.source/target",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/msmarco_split"),
        help="Output directory for splits",
    )
    parser.add_argument(
        "--train-ratio", type=float, default=0.7, help="Train split ratio (default: 0.7)"
    )
    parser.add_argument(
        "--val-ratio", type=float, default=0.15, help="Val split ratio (default: 0.15)"
    )

    args = parser.parse_args()

    split_data(args.input_dir, args.output_dir, args.train_ratio, args.val_ratio)
