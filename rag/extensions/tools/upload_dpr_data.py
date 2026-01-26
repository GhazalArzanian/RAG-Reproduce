#!/usr/bin/env python3
"""
Quick script to upload DPR evaluation data to Modal volume.
"""
import modal
import os
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Upload DPR evaluation data to Modal volume")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Local directory containing DPR data (default: from DPR_DATA_DIR env or ./extensions/local/data/dpr_data)"
    )
    args = parser.parse_args()

    print("=" * 80)
    print("Uploading DPR evaluation data to Modal volume")
    print("=" * 80)

    # Get the volume
    dpr_data_volume = modal.Volume.from_name("dpr-evaluation-data", create_if_missing=True)

    # Local data directory - priority: CLI arg > environment variable > default
    root_dir = Path(__file__).resolve().parents[2]
    default_dir = root_dir / "extensions" / "local" / "data" / "dpr_data"
    local_data_dir = Path(args.data_dir or os.environ.get("DPR_DATA_DIR") or default_dir)

    if not local_data_dir.exists():
        raise FileNotFoundError(f"Local DPR data directory not found: {local_data_dir}")

    # Get list of files to upload (exclude subdirectories)
    files = [f for f in local_data_dir.glob("*") if f.is_file()]

    if not files:
        raise FileNotFoundError(f"No files found in {local_data_dir}")

    print(f"\nFound {len(files)} files to upload:")
    for f in files:
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  - {f.name} ({size_mb:.1f} MB)")

    print(f"\nTotal size: {sum(f.stat().st_size for f in files) / (1024**3):.2f} GB")
    print()

    # Upload files to volume
    print("Uploading files to Modal volume...")
    print("This may take several minutes for large files...")
    print()

    with dpr_data_volume.batch_upload() as batch:
        for i, file_path in enumerate(files, 1):
            remote_path = f"/{file_path.name}"
            print(f"[{i}/{len(files)}] Uploading {file_path.name}...")
            batch.put_file(str(file_path), remote_path)
            print(f"  ✓ Uploaded: {file_path.name}")

    print()
    print("=" * 80)
    print("DPR evaluation data uploaded successfully!")
    print("=" * 80)
    print()
    print("You can now run evaluations with:")
    print("  modal run extensions/modal/modal_rag_eval.py::run_e2e --dataset biencoder-nq-dev --max-questions 10")

if __name__ == "__main__":
    main()
