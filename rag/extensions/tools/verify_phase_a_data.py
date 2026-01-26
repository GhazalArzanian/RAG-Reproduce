#!/usr/bin/env python3
"""
Verify Phase A Data Prerequisites - Cross-platform data verification
Checks all requirements before running Phase A evaluations.

Exit codes:
    0: All checks passed  
    1: Missing prerequisites
"""

import sys
from pathlib import Path

def check_dpr_data(data_dir):
    """Check DPR evaluation data."""
    required = ["biencoder-nq-dev", "biencoder-trivia-dev", "biencoder-webq-dev"]
    missing = []
    
    for dataset in required:
        for ext in [".questions", ".pages", ".answers_qa"]:
            if not (data_dir / f"{dataset}{ext}").exists():
                missing.append(f"{dataset}{ext}")
    
    return len(missing) == 0, missing

def main():
    print("=" * 80)
    print("PHASE A DATA VERIFICATION")
    print("=" * 80)
    
    root_dir = Path(__file__).resolve().parents[2]
    data_dir = root_dir / "extensions" / "local" / "data" / "dpr_data"
    ready, missing = check_dpr_data(data_dir)
    
    if ready:
        print(f"✓ All DPR data files present")
        print("\nReady to run Phase A!")
        return 0
    else:
        print(f"✗ Missing {len(missing)} files")
        print("\nRun data preparation:")
        print("  ./extensions/local/download/download_dpr_eval.sh --name biencoder-nq-dev")
        return 1

if __name__ == "__main__":
    sys.exit(main())
