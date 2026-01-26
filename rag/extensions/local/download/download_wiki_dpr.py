#!/usr/bin/env python3
import argparse
import os
import sys
from pathlib import Path

from datasets import load_dataset

# Workarounds for macOS OpenMP + faiss/tensor libs collisions.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("HF_DATASETS_TRUST_REMOTE_CODE", "1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the full wiki_dpr dataset + FAISS index into the HF cache."
    )
    parser.add_argument("--dataset_name", default="wiki_dpr")
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--index_name",
        default="compressed",  # Changed to compressed (matches RAG paper & transformers default)
        choices=["exact", "compressed"],
        help="Index type to download. 'compressed' (default) matches RAG paper methodology.",
    )
    parser.add_argument(
        "--use_dummy_dataset",
        action="store_true",
        help="Download the tiny dummy dataset (for a quick smoke test).",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional dataset revision (commit hash or tag).",
    )
    parser.add_argument(
        "--cache_dir",
        default=None,
        help="HF datasets cache directory (default: extensions/local/datasets_cache).",
    )
    return parser.parse_args()


def load_with_optional_trust(*args, **kwargs):
    try:
        return load_dataset(*args, **kwargs, trust_remote_code=True)
    except TypeError:
        return load_dataset(*args, **kwargs)


def main() -> int:
    args = parse_args()
    default_cache_dir = os.environ.get("HF_DATASETS_CACHE")
    if args.cache_dir is None:
        args.cache_dir = default_cache_dir or str(Path(__file__).resolve().parents[1] / "datasets_cache")
    os.environ["HF_DATASETS_CACHE"] = args.cache_dir
    print(
        "Downloading wiki_dpr. This is large and can take a long time (tens of GB).",
        file=sys.stderr,
    )

    dataset = load_with_optional_trust(
        args.dataset_name,
        with_embeddings=True,
        with_index=True,
        index_name=args.index_name,
        split=args.split,
        dummy=args.use_dummy_dataset,
        cache_dir=args.cache_dir,
        revision=args.revision,
    )
    print(dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
