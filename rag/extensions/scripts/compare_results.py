#!/usr/bin/env python3
"""Compare local subset vs Modal full dataset results.

This script helps understand the expected performance differences between
local subset evaluation (1.3M passages) and Modal full evaluation (21M passages).
"""

import argparse
import sys
from pathlib import Path


def load_results_txt(path):
    """Load results from text file with metrics."""
    results = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Try to parse metric lines like "EM: 32.5" or "Precision@1: 45.2"
            if ':' in line:
                parts = line.split(':')
                if len(parts) == 2:
                    key = parts[0].strip().lower().replace('@', '_at_').replace(' ', '_')
                    try:
                        value = float(parts[1].strip().rstrip('%'))
                        results[key] = value
                    except ValueError:
                        continue
    return results


def load_results_json(path):
    """Load results from JSON file."""
    import json
    with open(path) as f:
        return json.load(f)


def load_results(path):
    """Load results from file (auto-detect format)."""
    path = Path(path)
    if not path.exists():
        print(f"Error: File not found: {path}")
        sys.exit(1)

    if path.suffix == '.json':
        return load_results_json(path)
    else:
        return load_results_txt(path)


def compare_metrics(local, modal, verbose=False):
    """Compare and explain differences between local and Modal results."""
    print("\n" + "="*70)
    print("  Results Comparison: Local Subset vs Modal Full")
    print("="*70)
    print()

    # Common metric names to look for
    metric_variants = {
        'precision_at_1': ['precision_at_1', 'precision@1', 'p@1', 'p_at_1'],
        'precision_at_5': ['precision_at_5', 'precision@5', 'p@5', 'p_at_5'],
        'precision_at_10': ['precision_at_10', 'precision@10', 'p@10', 'p_at_10'],
        'em': ['em', 'exact_match', 'exact_match_score'],
        'f1': ['f1', 'f1_score'],
    }

    found_metrics = []

    for canonical_name, variants in metric_variants.items():
        local_val = None
        modal_val = None

        # Find metric in local results
        for variant in variants:
            if variant in local:
                local_val = local[variant]
                break

        # Find metric in Modal results
        for variant in variants:
            if variant in modal:
                modal_val = modal[variant]
                break

        if local_val is not None and modal_val is not None:
            found_metrics.append(canonical_name)
            diff = modal_val - local_val
            diff_pct = (diff / modal_val) * 100 if modal_val > 0 else 0

            # Format metric name nicely
            display_name = canonical_name.replace('_', ' ').upper()

            print(f"{display_name}:")
            print(f"  Local (subset):  {local_val:6.2f}%")
            print(f"  Modal (full):    {modal_val:6.2f}%")
            print(f"  Difference:      {diff:+6.2f}% ({diff_pct:+5.1f}%)")

            # Explain difference
            if canonical_name.startswith('precision'):
                print(f"  Explanation: Subset has 1.3M passages (6.2% of full 21M)")
                print(f"               Lower P@k expected due to smaller corpus")
            elif canonical_name in ['em', 'f1']:
                print(f"  Explanation: Generation quality should be similar")
                print(f"               Difference mainly from retrieval impact")

            # Add status indicator
            if canonical_name == 'em':
                if local_val >= 30:
                    print(f"  Status: ✓ Local meets threshold (>30%)")
                else:
                    print(f"  Status: ⚠ Local below threshold (expected >30%)")
                if modal_val >= 44:
                    print(f"         ✓ Modal meets paper target (>44%)")
                else:
                    print(f"         ⚠ Modal below paper target (expected >44%)")
            elif canonical_name == 'precision_at_1':
                if local_val >= 40:
                    print(f"  Status: ✓ Local meets threshold (>40%)")
                else:
                    print(f"  Status: ⚠ Local below threshold (expected >40%)")

            print()

    if not found_metrics:
        print("⚠️  No common metrics found in both result files.")
        print()
        if verbose:
            print("Local results keys:", list(local.keys()))
            print("Modal results keys:", list(modal.keys()))
        print()

    print("="*70)
    print()

    # Summary
    if 'em' in found_metrics:
        local_em = local.get('em', 0)
        modal_em = modal.get('em', 0)
        if local_em >= 30 and modal_em >= 44:
            print("✅ Both environments meet expected thresholds!")
            print("   Changes validated - ready for production use.")
        elif local_em < 20:
            print("⚠️  Local EM is very low (<20%)!")
            print("   Check that generation fixes are applied:")
            print("   - bad_words_ids removed")
            print("   - min_length set to 5")
            print("   - Answers are >1 token")
        else:
            print("📊 Results look reasonable but below targets.")
            print("   Local may need more tuning or dataset may differ.")
    else:
        print("ℹ️  Could not determine EM scores for full assessment.")

    print()


def main():
    parser = argparse.ArgumentParser(
        description="Compare local and Modal evaluation results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compare text result files
  python extensions/scripts/compare_results.py --local results_local.txt --modal results_modal.txt

  # Compare JSON result files
  python extensions/scripts/compare_results.py --local results_local.json --modal results_modal.json

  # Verbose output (show all keys)
  python extensions/scripts/compare_results.py --local results_local.txt --modal results_modal.txt --verbose
        """
    )

    parser.add_argument(
        "--local",
        required=True,
        help="Path to local results file (txt or json)"
    )
    parser.add_argument(
        "--modal",
        required=True,
        help="Path to Modal results file (txt or json)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed output including all metric keys"
    )

    args = parser.parse_args()

    # Load results
    try:
        local = load_results(args.local)
        modal = load_results(args.modal)
    except Exception as e:
        print(f"Error loading results: {e}")
        sys.exit(1)

    # Compare
    compare_metrics(local, modal, verbose=args.verbose)


if __name__ == "__main__":
    main()
