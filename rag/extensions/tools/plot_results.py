#!/usr/bin/env python3
"""Generate comparison plots for RAG evaluation results.

This script creates publication-quality comparison charts between
paper results and our reproduction results.

Usage:
    python extensions/tools/plot_results.py [--results-json extensions/results/phase_a/table1_results.json]
"""

import json
import argparse
from pathlib import Path
import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
except ImportError:
    print("Error: matplotlib not installed")
    print("Install with: pip install matplotlib")
    exit(1)


def plot_table1_comparison(results: dict, output_dir: Path):
    """Generate comparison bar chart for Table 1 (Open-Domain QA).

    Creates a grouped bar chart comparing paper vs reproduction results
    for both RAG-Token and RAG-Sequence models across all datasets.

    Args:
        results: Results dictionary from parse_results.py
        output_dir: Directory to save plots
    """
    datasets = ["NQ", "TriviaQA", "WebQuestions", "CuratedTrec"]
    models = ["RAG-Token", "RAG-Sequence"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    colors = {
        "paper": "#2E86AB",      # Blue
        "ours": "#A23B72",       # Purple
        "missing": "#CCCCCC"     # Gray
    }

    for idx, model in enumerate(models):
        ax = axes[idx]

        # Extract values
        paper_vals = [results["paper_values"][ds][model] for ds in datasets]
        our_vals = [results["our_values"][ds][model] for ds in datasets]

        # Replace None with 0 for plotting, track which are missing
        our_vals_plot = [v if v is not None else 0 for v in our_vals]
        missing_mask = [v is None for v in our_vals]

        x = np.arange(len(datasets))
        width = 0.35

        # Plot bars
        bars1 = ax.bar(x - width/2, paper_vals, width, label='Paper (test set)',
                      color=colors["paper"], alpha=0.9)
        bars2 = ax.bar(x + width/2, our_vals_plot, width, label='Ours (dev set)',
                      color=[colors["missing"] if m else colors["ours"]
                            for m in missing_mask],
                      alpha=0.9)

        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.1f}',
                           ha='center', va='bottom', fontsize=9)

        # Styling
        ax.set_ylabel('Exact Match (%)', fontsize=11)
        ax.set_title(f'{model}', fontsize=13, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=45, ha='right')
        ax.legend(loc='upper right', fontsize=9)
        ax.set_ylim(0, 80)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle('Table 1: Open-Domain QA Reproduction', fontsize=15, fontweight='bold')
    plt.tight_layout()

    output_path = output_dir / "table1_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")

    # Also save PDF for publications
    output_path_pdf = output_dir / "table1_comparison.pdf"
    plt.savefig(output_path_pdf, bbox_inches='tight')
    print(f"Saved: {output_path_pdf}")

    plt.close()


def plot_table1_delta(results: dict, output_dir: Path):
    """Generate delta plot showing difference from paper results.

    Creates a heatmap-style visualization of the delta between our
    results and paper results.

    Args:
        results: Results dictionary from parse_results.py
        output_dir: Directory to save plots
    """
    datasets = ["NQ", "TriviaQA", "WebQuestions", "CuratedTrec"]
    models = ["RAG-Token", "RAG-Sequence"]

    # Calculate deltas
    deltas = []
    for model in models:
        model_deltas = []
        for dataset in datasets:
            paper_val = results["paper_values"][dataset][model]
            our_val = results["our_values"][dataset][model]
            if our_val is not None:
                delta = our_val - paper_val
            else:
                delta = None
            model_deltas.append(delta)
        deltas.append(model_deltas)

    fig, ax = plt.subplots(figsize=(10, 5))

    # Create bar chart for deltas
    x = np.arange(len(datasets))
    width = 0.35

    for idx, (model, model_deltas) in enumerate(zip(models, deltas)):
        # Replace None with 0 for plotting
        deltas_plot = [d if d is not None else 0 for d in model_deltas]
        colors_bars = ['#27AE60' if d and d > 0 else '#E74C3C' if d and d < 0 else '#95A5A6'
                      for d in model_deltas]

        offset = (idx - 0.5) * width
        bars = ax.bar(x + offset, deltas_plot, width, label=model,
                     color=colors_bars, alpha=0.8)

        # Add value labels
        for bar, delta in zip(bars, model_deltas):
            if delta is not None:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{delta:+.1f}',
                       ha='center', va='bottom' if height >= 0 else 'top',
                       fontsize=9)

    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax.set_ylabel('Δ Exact Match (% points)', fontsize=11)
    ax.set_title('Delta from Paper Results (Ours - Paper)', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=45, ha='right')
    ax.legend(loc='best', fontsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()

    output_path = output_dir / "table1_delta.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")

    plt.close()


def plot_summary_grid(results: dict, output_dir: Path):
    """Generate a comprehensive summary grid.

    Creates a 2x2 grid showing different views of the results.

    Args:
        results: Results dictionary from parse_results.py
        output_dir: Directory to save plots
    """
    datasets = ["NQ", "TriviaQA", "WebQuestions", "CuratedTrec"]
    models = ["RAG-Token", "RAG-Sequence"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: RAG-Token comparison
    ax = axes[0, 0]
    paper_vals = [results["paper_values"][ds]["RAG-Token"] for ds in datasets]
    our_vals = [results["our_values"][ds]["RAG-Token"] for ds in datasets]
    our_vals_plot = [v if v is not None else 0 for v in our_vals]

    x = np.arange(len(datasets))
    width = 0.35
    ax.bar(x - width/2, paper_vals, width, label='Paper', color='#2E86AB')
    ax.bar(x + width/2, our_vals_plot, width, label='Ours', color='#A23B72')
    ax.set_title('RAG-Token Model', fontweight='bold')
    ax.set_ylabel('Exact Match (%)')
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 80)
    ax.grid(axis='y', alpha=0.3)

    # Plot 2: RAG-Sequence comparison
    ax = axes[0, 1]
    paper_vals = [results["paper_values"][ds]["RAG-Sequence"] for ds in datasets]
    our_vals = [results["our_values"][ds]["RAG-Sequence"] for ds in datasets]
    our_vals_plot = [v if v is not None else 0 for v in our_vals]

    ax.bar(x - width/2, paper_vals, width, label='Paper', color='#2E86AB')
    ax.bar(x + width/2, our_vals_plot, width, label='Ours', color='#A23B72')
    ax.set_title('RAG-Sequence Model', fontweight='bold')
    ax.set_ylabel('Exact Match (%)')
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 80)
    ax.grid(axis='y', alpha=0.3)

    # Plot 3: Scatter plot (Our results vs Paper)
    ax = axes[1, 0]
    all_paper = []
    all_ours = []
    labels = []

    for dataset in datasets:
        for model in models:
            paper_val = results["paper_values"][dataset][model]
            our_val = results["our_values"][dataset][model]
            if our_val is not None:
                all_paper.append(paper_val)
                all_ours.append(our_val)
                labels.append(f"{dataset[:3]}-{model.split('-')[1][0]}")

    ax.scatter(all_paper, all_ours, s=100, alpha=0.7, color='#A23B72')
    for i, label in enumerate(labels):
        ax.annotate(label, (all_paper[i], all_ours[i]),
                   xytext=(5, 5), textcoords='offset points', fontsize=8)

    # Add diagonal line (perfect reproduction)
    lims = [min(all_paper + all_ours) - 5, max(all_paper + all_ours) + 5]
    ax.plot(lims, lims, 'k--', alpha=0.5, linewidth=1, label='Perfect match')
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel('Paper EM (%)')
    ax.set_ylabel('Our EM (%)')
    ax.set_title('Reproduction Accuracy', fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_aspect('equal')

    # Plot 4: Coverage summary
    ax = axes[1, 1]
    ax.axis('off')

    # Calculate statistics
    total_evals = len(datasets) * len(models)
    completed = sum(1 for ds in datasets for m in models
                   if results["our_values"][ds][m] is not None)

    summary_text = f"""
    Phase A Summary
    {'='*40}

    Evaluations: {completed}/{total_evals} completed

    Average Delta:
    """

    all_deltas = []
    for dataset in datasets:
        for model in models:
            paper_val = results["paper_values"][dataset][model]
            our_val = results["our_values"][dataset][model]
            if our_val is not None:
                all_deltas.append(our_val - paper_val)

    if all_deltas:
        avg_delta = np.mean(all_deltas)
        summary_text += f"  {avg_delta:+.2f} percentage points\n\n"

        summary_text += "Per Model:\n"
        for model in models:
            model_deltas = []
            for dataset in datasets:
                paper_val = results["paper_values"][dataset][model]
                our_val = results["our_values"][dataset][model]
                if our_val is not None:
                    model_deltas.append(our_val - paper_val)
            if model_deltas:
                avg = np.mean(model_deltas)
                summary_text += f"  {model}: {avg:+.2f}%\n"

    ax.text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
           verticalalignment='center')

    fig.suptitle('RAG Paper Reproduction - Phase A Results',
                fontsize=16, fontweight='bold')
    plt.tight_layout()

    output_path = output_dir / "summary_grid.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")

    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot RAG evaluation results")
    parser.add_argument(
        "--results-json",
        type=Path,
        default=Path("extensions/results/phase_a/table1_results.json"),
        help="JSON file with parsed results"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for plots (default: same as JSON file)"
    )
    args = parser.parse_args()

    results_json = args.results_json
    if not results_json.exists():
        print(f"Error: Results JSON not found: {results_json}")
        print("Run parse_results.py first!")
        return 1

    # Load results
    with open(results_json) as f:
        results = json.load(f)

    # Determine output directory
    output_dir = args.output_dir or results_json.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating plots from: {results_json}")
    print(f"Output directory: {output_dir}")
    print("")

    # Generate all plots
    plot_table1_comparison(results, output_dir)
    plot_table1_delta(results, output_dir)
    plot_summary_grid(results, output_dir)

    print("")
    print("All plots generated successfully!")
    print(f"View plots in: {output_dir}")

    return 0


if __name__ == "__main__":
    exit(main())
