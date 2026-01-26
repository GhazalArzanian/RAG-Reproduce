#!/usr/bin/env python3
"""
Visualize k-value ablation results.

Usage:
    python extensions/tools/plot_k_ablation.py --data extensions/results/k_ablation_summary.json --output extensions/results/k_ablation_chart.png
"""

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
mpl.rcParams['figure.dpi'] = 300
mpl.rcParams['font.size'] = 12


def plot_k_ablation(data_file: Path, output_file: Path):
    """Create k-value ablation visualization."""

    # Load data
    with open(data_file) as f:
        data = json.load(f)

    k_values = data['k_values']
    em_scores = data['em_scores']
    f1_scores = data['f1_scores']
    optimal_k = data.get('optimal_k', k_values[em_scores.index(max(em_scores))])

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot lines
    ax.plot(k_values, em_scores, marker='o', linewidth=2, markersize=8,
            label='Exact Match (EM)', color='#2E86AB')
    ax.plot(k_values, f1_scores, marker='s', linewidth=2, markersize=8,
            label='F1 Score', color='#A23B72')

    # Highlight optimal k
    opt_idx = k_values.index(optimal_k)
    ax.axvline(x=optimal_k, color='red', linestyle='--', alpha=0.5, linewidth=1.5)
    ax.scatter([optimal_k], [em_scores[opt_idx]], s=200, color='red',
               marker='*', zorder=5, label=f'Optimal k={optimal_k}')

    # Highlight paper default (k=5)
    if 5 in k_values:
        ax.axvline(x=5, color='gray', linestyle=':', alpha=0.5, linewidth=1.5)
        paper_idx = k_values.index(5)
        ax.text(5, max(em_scores) * 0.95, 'Paper default\n(k=5)',
                ha='center', fontsize=10, color='gray')

    # Labels and title
    ax.set_xlabel('Number of Retrieved Documents (k)', fontsize=14)
    ax.set_ylabel('Score (%)', fontsize=14)
    ax.set_title('RAG-Token Performance vs Retrieval Depth\n(Natural Questions dev set)',
                 fontsize=16, pad=20)

    # Grid and legend
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', frameon=True, shadow=True, fontsize=11)

    # Set x-axis ticks
    ax.set_xticks(k_values)
    ax.set_xticklabels([str(k) for k in k_values])

    # Add insight text box
    insight = data.get('insight', '')
    if insight:
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.05, 0.05, insight, transform=ax.transAxes, fontsize=10,
                verticalalignment='bottom', bbox=props, wrap=True)

    # Tight layout
    plt.tight_layout()

    # Save
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.savefig(output_file.with_suffix('.pdf'), bbox_inches='tight')

    print(f"✓ Saved plot to {output_file}")
    print(f"✓ Saved PDF to {output_file.with_suffix('.pdf')}")

    # Close
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot k-value ablation results")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("extensions/results/k_ablation_summary.json"),
        help="Input JSON file with k-value data",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("extensions/results/k_ablation_chart.png"),
        help="Output PNG file for plot",
    )

    args = parser.parse_args()

    if not args.data.exists():
        print(f"❌ Error: {args.data} not found")
        print("Run parse_k_ablation.py first to generate the summary JSON")
        exit(1)

    plot_k_ablation(args.data, args.output)
