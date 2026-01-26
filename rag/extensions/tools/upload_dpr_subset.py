#!/usr/bin/env python3
"""
Upload only the essential DPR evaluation files (questions and answers only, not the large .json files).
"""
import modal
import os
import argparse
from pathlib import Path
import time

def main():
    parser = argparse.ArgumentParser(description="Upload essential DPR evaluation data to Modal volume")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Local directory containing DPR data (default: from DPR_DATA_DIR env or ./extensions/local/data/dpr_data)"
    )
    args = parser.parse_args()

    print("=" * 80)
    print("Uploading essential DPR evaluation data to Modal volume")
    print("=" * 80)

    # Get the volume
    dpr_data_volume = modal.Volume.from_name("dpr-evaluation-data", create_if_missing=True)

    # Local data directory - priority: CLI arg > environment variable > default
    root_dir = Path(__file__).resolve().parents[2]
    default_dir = root_dir / "extensions" / "local" / "data" / "dpr_data"
    local_data_dir = Path(args.data_dir or os.environ.get("DPR_DATA_DIR") or default_dir)

    if not local_data_dir.exists():
        raise FileNotFoundError(f"Local DPR data directory not found: {local_data_dir}")

    # Upload only .questions, .answers_qa, .answers_ans, and .pages files (skip large .json files)
    patterns = ["*.questions", "*.answers_qa", "*.answers_ans", "*.pages"]
    files = []
    for pattern in patterns:
        files.extend(local_data_dir.glob(pattern))

    files = sorted(set(files))  # Remove duplicates and sort

    if not files:
        raise FileNotFoundError(f"No matching files found in {local_data_dir}")

    print(f"\nFound {len(files)} files to upload:")
    total_size = 0
    for f in files:
        size_mb = f.stat().st_size / (1024 * 1024)
        total_size += f.stat().st_size
        print(f"  - {f.name} ({size_mb:.1f} MB)")

    print(f"\nTotal size: {total_size / (1024**2):.1f} MB")
    print()

    # Upload files to volume ONE AT A TIME to avoid connection issues
    print("Uploading files to Modal volume...")
    print()

    for i, file_path in enumerate(files, 1):
        remote_path = f"/{file_path.name}"
        print(f"[{i}/{len(files)}] Uploading {file_path.name}...")

        try:
            # Upload one file at a time
            with dpr_data_volume.batch_upload() as batch:
                batch.put_file(str(file_path), remote_path)
            print(f"  ✓ Uploaded: {file_path.name}")
            time.sleep(0.5)  # Small delay between uploads
        except Exception as e:
            print(f"  ✗ Failed to upload {file_path.name}: {e}")
            print(f"  Retrying...")
            try:
                with dpr_data_volume.batch_upload() as batch:
                    batch.put_file(str(file_path), remote_path)
                print(f"  ✓ Uploaded on retry: {file_path.name}")
            except Exception as e2:
                print(f"  ✗ Failed again: {e2}")
                raise

    print()
    print("=" * 80)
    print("Essential DPR evaluation data uploaded successfully!")
    print("=" * 80)
    print()
    print("Verifying upload...")

if __name__ == "__main__":
    main()
