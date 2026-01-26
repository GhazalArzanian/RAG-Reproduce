#!/usr/bin/env python3
"""Parse Modal evaluation results and generate comparison tables.

This script extracts metrics from evaluation result files and generates
structured JSON for comparison with paper results.

Usage:
    python extensions/tools/parse_results.py [--results-dir extensions/results/phase_a]
"""

import json
import re
import argparse
from pathlib import Path
from typing import Dict, Optional


def parse_metrics_file(path: Path) -> Dict[str, float]:
    """Extract EM and F1 from metrics file.

    Args:
        path: Path to metrics file

    Returns:
        Dictionary with 'EM' and 'F1' keys
    """
    try:
        text = path.read_text()

        # Extract Exact Match percentage
        em_match = re.search(r'Exact Match:\s*([\d.]+)%?', text)
        em = float(em_match.group(1)) if em_match else None

        # Extract F1 Score percentage
        f1_match = re.search(r'F1 Score:\s*([\d.]+)%?', text)
        f1 = float(f1_match.group(1)) if f1_match else None

        return {"EM": em, "F1": f1}
    except Exception as e:
        print(f"Warning: Failed to parse {path}: {e}")
        return {"EM": None, "F1": None}


def parse_metrics_json(path: Path) -> Dict[str, float]:
    """Extract EM and F1 from metrics JSON file."""
    try:
        data = json.loads(path.read_text())
        metrics = data.get("metrics", {})
        return {"EM": metrics.get("exact_match"), "F1": metrics.get("f1")}
    except Exception as e:
        print(f"Warning: Failed to parse {path}: {e}")
        return {"EM": None, "F1": None}


def parse_generation_metrics(path: Path) -> Dict[str, float]:
    """Extract BLEU and Rouge from generation metrics file.

    Args:
        path: Path to generation metrics JSON file

    Returns:
        Dictionary with 'BLEU-1' and 'Rouge-L' keys
    """
    try:
        data = json.loads(path.read_text())
        return {
            "BLEU-1": data.get("BLEU-1"),
            "Rouge-L": data.get("Rouge-L"),
        }
    except Exception as e:
        print(f"Warning: Failed to parse {path}: {e}")
        return {"BLEU-1": None, "Rouge-L": None}


def generate_table1_results(results_dir: Path) -> Dict:
    """Generate Table 1: Open-Domain QA comparison.

    Args:
        results_dir: Directory containing Phase A results

    Returns:
        Structured results dictionary
    """
    # Paper values from Table 1
    paper_values = {
        "NQ": {"RAG-Token": 44.1, "RAG-Sequence": 44.5},
        "TriviaQA": {"RAG-Token": 55.2, "RAG-Sequence": 56.8},
        "WebQuestions": {"RAG-Token": 66.1, "RAG-Sequence": 68.0},
        "CuratedTrec": {"RAG-Token": 45.5, "RAG-Sequence": 45.2}
    }

    # Dataset mapping
    dataset_map = {
        "biencoder-nq-dev": "NQ",
        "biencoder-trivia-dev": "TriviaQA",
        "biencoder-webq-dev": "WebQuestions",
        "biencoder-curated-dev": "CuratedTrec"
    }

    # Model mapping
    model_map = {
        "rag-sequence-nq": "RAG-Sequence",
        "rag-token-nq": "RAG-Token"
    }

    # Initialize our values
    our_values = {
        "NQ": {"RAG-Token": None, "RAG-Sequence": None},
        "TriviaQA": {"RAG-Token": None, "RAG-Sequence": None},
        "WebQuestions": {"RAG-Token": None, "RAG-Sequence": None},
        "CuratedTrec": {"RAG-Token": None, "RAG-Sequence": None}
    }

    # Prefer timestamped run directories with metrics.json
    latest_runs = {}
    for run_dir in results_dir.iterdir():
        if not run_dir.is_dir():
            continue

        parts = run_dir.name.split("_")
        if len(parts) < 5:
            continue

        timestamp = "_".join(parts[:2])
        model_short = parts[2]
        dataset = parts[3]
        eval_type = parts[4]

        if eval_type != "e2e":
            continue

        key = (model_short, dataset)
        if key not in latest_runs or timestamp > latest_runs[key]["timestamp"]:
            latest_runs[key] = {"timestamp": timestamp, "path": run_dir}

    if latest_runs:
        for (model_short, dataset), info in latest_runs.items():
            if model_short not in model_map:
                print(f"Warning: Unknown model {model_short}")
                continue
            if dataset not in dataset_map:
                print(f"Warning: Unknown dataset {dataset}")
                continue

            metrics_path = info["path"] / "metrics.json"
            if not metrics_path.exists():
                print(f"Warning: Missing metrics.json in {info['path']}")
                continue

            display_name = dataset_map[dataset]
            model_name = model_map[model_short]
            metrics = parse_metrics_json(metrics_path)

            if metrics["EM"] is not None:
                our_values[display_name][model_name] = metrics["EM"]
                print(f"Parsed: {model_name} on {display_name} = {metrics['EM']:.1f}% EM")
    else:
        # Fallback: parse legacy *_e2e_metrics.txt files
        for metrics_file in results_dir.glob("*_e2e_metrics.txt"):
            # Parse filename: {model}_{dataset}_e2e_metrics.txt
            stem = metrics_file.stem.replace("_e2e_metrics", "")

            # Extract model and dataset
            if stem.startswith("rag-sequence-nq_"):
                model_name = "RAG-Sequence"
                dataset = stem.replace("rag-sequence-nq_", "")
            elif stem.startswith("rag-token-nq_"):
                model_name = "RAG-Token"
                dataset = stem.replace("rag-token-nq_", "")
            else:
                print(f"Warning: Could not parse filename {metrics_file.name}")
                continue

            if dataset not in dataset_map:
                print(f"Warning: Unknown dataset {dataset}")
                continue

            display_name = dataset_map[dataset]
            metrics = parse_metrics_file(metrics_file)

            if metrics["EM"] is not None:
                our_values[display_name][model_name] = metrics["EM"]
                print(f"Parsed: {model_name} on {display_name} = {metrics['EM']:.1f}% EM")

    return {
        "table": "Table 1: Open-Domain QA",
        "metric": "Exact Match (%)",
        "paper_values": paper_values,
        "our_values": our_values,
        "notes": "Our results use dev sets; paper uses test sets (not publicly available)"
    }


def generate_markdown_table(results: Dict) -> str:
    """Generate markdown table from results.

    Args:
        results: Results dictionary from generate_table1_results

    Returns:
        Markdown formatted table string
    """
    lines = []
    lines.append(f"# {results['table']}")
    lines.append("")
    lines.append(f"**Metric:** {results['metric']}")
    lines.append("")

    # Paper results
    lines.append("## Paper Results (Test Sets)")
    lines.append("")
    lines.append("| Dataset | RAG-Token | RAG-Sequence |")
    lines.append("|---------|-----------|--------------|")

    for dataset in ["NQ", "TriviaQA", "WebQuestions", "CuratedTrec"]:
        token = results["paper_values"][dataset]["RAG-Token"]
        sequence = results["paper_values"][dataset]["RAG-Sequence"]
        lines.append(f"| {dataset:13s} | {token:9.1f} | {sequence:12.1f} |")

    lines.append("")

    # Our results
    lines.append("## Our Results (Dev Sets)")
    lines.append("")
    lines.append("| Dataset | RAG-Token | RAG-Sequence | Token Δ | Seq Δ |")
    lines.append("|---------|-----------|--------------|---------|-------|")

    for dataset in ["NQ", "TriviaQA", "WebQuestions", "CuratedTrec"]:
        our_token = results["our_values"][dataset]["RAG-Token"]
        our_seq = results["our_values"][dataset]["RAG-Sequence"]
        paper_token = results["paper_values"][dataset]["RAG-Token"]
        paper_seq = results["paper_values"][dataset]["RAG-Sequence"]

        token_str = f"{our_token:9.1f}" if our_token is not None else "N/A      "
        seq_str = f"{our_seq:12.1f}" if our_seq is not None else "N/A         "

        if our_token is not None:
            delta_token = our_token - paper_token
            delta_token_str = f"{delta_token:+7.1f}"
        else:
            delta_token_str = "N/A    "

        if our_seq is not None:
            delta_seq = our_seq - paper_seq
            delta_seq_str = f"{delta_seq:+5.1f}"
        else:
            delta_seq_str = "N/A  "

        lines.append(f"| {dataset:13s} | {token_str} | {seq_str} | {delta_token_str} | {delta_seq_str} |")

    lines.append("")
    lines.append(f"**Note:** {results['notes']}")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Parse RAG evaluation results")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("extensions/results/phase_a"),
        help="Directory containing evaluation results"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON file (default: {results_dir}/table1_results.json)"
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Also output markdown table"
    )
    args = parser.parse_args()

    results_dir = args.results_dir
    if not results_dir.exists():
        print(f"Error: Results directory not found: {results_dir}")
        print("Run Phase A evaluations first!")
        return 1

    print(f"Parsing results from: {results_dir}")
    print("")

    # Generate Table 1 results
    table1_results = generate_table1_results(results_dir)

    # Determine output path
    output_path = args.output or (results_dir / "table1_results.json")

    # Write JSON
    with open(output_path, "w") as f:
        json.dump(table1_results, f, indent=2)

    print("")
    print(f"Results saved to: {output_path}")

    # Generate markdown if requested
    if args.markdown:
        markdown = generate_markdown_table(table1_results)
        markdown_path = output_path.with_suffix(".md")
        markdown_path.write_text(markdown)
        print(f"Markdown table saved to: {markdown_path}")
        print("")
        print(markdown)

    return 0


if __name__ == "__main__":
    exit(main())
