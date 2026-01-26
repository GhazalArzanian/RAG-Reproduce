#!/usr/bin/env python3
"""
Parse k-value ablation results from Modal evaluation runs.

Usage:
    python extensions/tools/parse_k_ablation.py --results-dir extensions/results/k_ablation --output extensions/results/k_ablation_summary.json
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List


def find_k_value_results(results_dir: Path) -> Dict[int, Dict]:
    """Find all k-value evaluation results."""

    results = {}

    # Look for timestamped directories with metrics.json
    for subdir in results_dir.iterdir():
        if not subdir.is_dir():
            continue

        metrics_file = subdir / "metrics.json"
        if not metrics_file.exists():
            continue

        # Parse metrics
        metrics = json.loads(metrics_file.read_text())

        # Try to infer k-value from directory name or metrics
        # The directory name format is: YYYYMMDD_HHMMSS_model_dataset_eval-type
        # We need to check if this run corresponds to a specific k-value

        # For now, assume the user downloads results to k_ablation/k_1/, k_ablation/k_3/, etc.
        parent = subdir.parent.name
        if parent.startswith("k_"):
            k = int(parent.split("_")[1])
            results[k] = metrics

    return results


def parse_results(results_dir: Path) -> Dict:
    """Parse k-value ablation results."""

    print(f"Parsing k-value results from {results_dir}...")

    # Find results for each k-value
    k_results = find_k_value_results(results_dir)

    if not k_results:
        print("  ⚠️  No k-value results found!")
        print("     Expected directory structure:")
        print("       extensions/results/k_ablation/k_1/YYYYMMDD_HHMMSS.../metrics.json")
        print("       extensions/results/k_ablation/k_3/YYYYMMDD_HHMMSS.../metrics.json")
        print("       ...")
        return None

    # Sort by k-value
    k_values = sorted(k_results.keys())

    summary = {
        "k_values": k_values,
        "em_scores": [k_results[k]["exact_match"] for k in k_values],
        "f1_scores": [k_results[k]["f1_score"] for k in k_values],
        "num_questions": k_results[k_values[0]]["num_questions"],
        "model": "RAG-Token-NQ",
        "dataset": "Natural Questions (dev)",
    }

    # Find optimal k
    best_k_idx = summary["em_scores"].index(max(summary["em_scores"]))
    summary["optimal_k"] = k_values[best_k_idx]
    summary["optimal_em"] = summary["em_scores"][best_k_idx]

    # Calculate improvements
    baseline_idx = k_values.index(5) if 5 in k_values else 0
    baseline_em = summary["em_scores"][baseline_idx]
    improvement = summary["optimal_em"] - baseline_em

    summary["baseline_k"] = k_values[baseline_idx]
    summary["baseline_em"] = baseline_em
    summary["improvement_over_baseline"] = improvement

    # Generate insight
    if improvement > 2:
        insight = f"Significant improvement: k={summary['optimal_k']} provides +{improvement:.1f}% EM over k={summary['baseline_k']}"
    elif improvement > 0.5:
        insight = f"Moderate improvement: k={summary['optimal_k']} provides +{improvement:.1f}% EM over k={summary['baseline_k']}"
    elif improvement > -0.5:
        insight = f"Minimal difference: k={summary['optimal_k']} roughly matches k={summary['baseline_k']} baseline"
    else:
        insight = f"Baseline better: k={summary['baseline_k']} outperforms k={summary['optimal_k']} by {abs(improvement):.1f}%"

    summary["insight"] = insight

    print(f"  ✓ Found results for k values: {k_values}")
    print(f"  ✓ Optimal k: {summary['optimal_k']} (EM: {summary['optimal_em']:.2f}%)")
    print(f"  ✓ Improvement over baseline: +{improvement:.2f}%")
    print()

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parse k-value ablation results")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("extensions/results/k_ablation"),
        help="Directory containing k-value results",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("extensions/results/k_ablation_summary.json"),
        help="Output file for summary JSON",
    )

    args = parser.parse_args()

    summary = parse_results(args.results_dir)

    if summary:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2))
        print(f"✓ Saved summary to {args.output}")
        print()
        print("Insight:", summary["insight"])
    else:
        print("Failed to parse results.")
        exit(1)
