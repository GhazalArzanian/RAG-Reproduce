#!/usr/bin/env python3
"""Unified evaluation entry point for local and Modal environments.

This wrapper provides a simple interface to switch between local subset evaluation
and Modal full-dataset evaluation with explicit cost estimates and validation.

Usage:
    # Local evaluation (free, subset)
    python run_eval.py --env local --eval-mode retrieval
    python run_eval.py --env local --eval-mode e2e

    # Modal evaluation (paid, full dataset)
    python run_eval.py --env modal --eval-mode retrieval
    python run_eval.py --env modal --eval-mode e2e

    # Dry run (show what would execute)
    python run_eval.py --env local --eval-mode e2e --dry-run
"""

import argparse
import sys
import subprocess
from pathlib import Path

def load_config(env):
    """Load environment-specific configuration."""
    try:
        import yaml
    except ImportError:
        print("❌ PyYAML not installed. Run: pip install pyyaml")
        sys.exit(1)

    config_path = Path(f"config/{env}.yaml")
    if not config_path.exists():
        print(f"❌ Config not found: {config_path}")
        print("Available configs should be in config/ directory")
        sys.exit(1)

    with open(config_path) as f:
        return yaml.safe_load(f)


def estimate_cost(env, eval_mode, config):
    """Estimate execution cost and time."""
    if env == "local":
        costs = {
            "retrieval": "Free (~5-10 min)",
            "e2e": "Free (~15-20 min)"
        }
        return costs.get(eval_mode, "Unknown")
    elif env == "modal":
        # Load from config if available
        if "cost_estimates" in config and eval_mode in config["cost_estimates"]:
            return config["cost_estimates"][eval_mode]
        # Fallback defaults
        costs = {
            "retrieval": "~$0.50 (~15-20 min)",
            "e2e": "~$1.50 (~25-35 min)"
        }
        return costs.get(eval_mode, "Unknown")
    return "Unknown"


def validate_environment(env, config):
    """Check if environment is properly set up."""
    if env == "local":
        # Check dataset cache
        cache_dir = Path(config['dataset']['cache_dir'])
        if not cache_dir.exists():
            print(f"❌ Dataset cache not found: {cache_dir}")
            print("Run: ./local/download/download_wiki_dpr.sh --index_name exact")
            return False

        # Check if cache has data
        if not any(cache_dir.glob("*.arrow")):
            print(f"❌ Dataset cache is empty: {cache_dir}")
            print("Run: ./local/download/download_wiki_dpr.sh --index_name exact")
            return False

        print(f"✓ Dataset cache found: {cache_dir}")

    elif env == "modal":
        # Check modal installation
        try:
            import modal
            print("✓ Modal installed")
        except ImportError:
            print("❌ Modal not installed. Run: pip install modal")
            return False

        # Check if modal is authenticated
        try:
            # This will fail if not authenticated
            subprocess.run(["modal", "token", "current"],
                         capture_output=True, check=True)
            print("✓ Modal authenticated")
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("❌ Modal not authenticated. Run: modal token new")
            return False

    return True


def build_local_command(eval_mode, model, dataset, config):
    """Build command for local evaluation."""
    # Use eval_rag_subset.py for local (has subset dataset support)
    script = "eval_rag_subset.py"

    # Prepare DPR data path
    dpr_data_dir = Path("local/data/dpr_data")
    evaluation_set = dpr_data_dir / f"{dataset}.questions"

    if eval_mode == "retrieval":
        gold_data_path = dpr_data_dir / f"{dataset}.pages"
    else:  # e2e
        gold_data_path = dpr_data_dir / f"{dataset}.answers_qa"

    # Load parameters from config
    batch_size = config['evaluation'][eval_mode]['batch_size']
    seed = config['evaluation']['e2e'].get('seed', 42)
    min_length = config['evaluation']['e2e'].get('min_length', 5)
    max_length = config['evaluation']['e2e'].get('max_length', 50)
    num_beams = config['evaluation']['e2e'].get('num_beams', 4)

    cmd = [
        "python", script,
        "--model_name_or_path", model,
        "--eval_mode", eval_mode,
        "--evaluation_set", str(evaluation_set),
        "--gold_data_path", str(gold_data_path),
        "--eval_batch_size", str(batch_size),
        "--predictions_path", f"predictions_{eval_mode}_local.txt",
        "--seed", str(seed),
    ]

    if eval_mode == "e2e":
        cmd.extend([
            "--min_length", str(min_length),
            "--max_length", str(max_length),
            "--num_beams", str(num_beams),
        ])
    else:  # retrieval
        k = config['evaluation']['retrieval'].get('k', 1)
        cmd.extend([
            "--k", str(k),
        ])

    # Add FP16 flag if requested
    if config['model'].get('use_fp16', False):
        cmd.append("--use_fp16")

    return cmd


def build_modal_command(eval_mode, model, dataset, config):
    """Build command for Modal evaluation."""
    function_name = "run_e2e" if eval_mode == "e2e" else "run_retrieval"

    cmd = [
        "modal", "run", f"modal_rag_eval.py::{function_name}",
        "--model", model,
        "--dataset", dataset,
    ]

    # Add optional parameters
    if eval_mode == "e2e":
        batch_size = config['evaluation']['e2e']['batch_size']
        num_beams = config['evaluation']['e2e'].get('num_beams', 4)
        seed = config['evaluation']['e2e'].get('seed', 42)
        use_fp16 = config['model'].get('use_fp16', True)

        cmd.extend([
            "--batch_size", str(batch_size),
            "--num_beams", str(num_beams),
            "--seed", str(seed),
        ])
        if use_fp16:
            cmd.append("--use_fp16")
    else:  # retrieval
        batch_size = config['evaluation']['retrieval']['batch_size']
        k = config['evaluation']['retrieval'].get('k', 1)
        cmd.extend([
            "--batch_size", str(batch_size),
            "--k", str(k),
        ])

    return cmd


def main():
    parser = argparse.ArgumentParser(
        description="Unified RAG evaluation entry point",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Local subset evaluation (free, fast iteration)
  python run_eval.py --env local --eval-mode retrieval
  python run_eval.py --env local --eval-mode e2e

  # Modal full evaluation (paid, complete dataset)
  python run_eval.py --env modal --eval-mode retrieval
  python run_eval.py --env modal --eval-mode e2e

  # Dry run to see what would execute
  python run_eval.py --env local --eval-mode e2e --dry-run
        """
    )

    parser.add_argument(
        "--env",
        choices=["local", "modal"],
        required=True,
        help="Execution environment (local=subset, modal=full dataset)"
    )
    parser.add_argument(
        "--eval-mode",
        choices=["retrieval", "e2e"],
        required=True,
        help="Evaluation mode (retrieval=P@k, e2e=EM/F1)"
    )
    parser.add_argument(
        "--model",
        default="facebook/rag-sequence-nq",
        help="Model name or path (default: facebook/rag-sequence-nq)"
    )
    parser.add_argument(
        "--dataset",
        default="biencoder-nq-dev",
        help="DPR evaluation dataset (default: biencoder-nq-dev)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would run without executing"
    )

    args = parser.parse_args()

    # Load configuration
    print(f"Loading configuration for {args.env} environment...")
    config = load_config(args.env)

    # Validate environment
    print(f"\nValidating {args.env} environment setup...")
    if not validate_environment(args.env, config):
        print("\n❌ Environment validation failed!")
        sys.exit(1)

    # Show cost estimate
    cost = estimate_cost(args.env, args.eval_mode, config)

    print("\n" + "="*70)
    print(f"  RAG Evaluation - {args.env.upper()} Environment")
    print("="*70)
    print(f"  Mode:          {args.eval_mode}")
    print(f"  Model:         {args.model}")
    print(f"  Dataset:       {args.dataset}")
    print(f"  Cost/Time:     {cost}")

    if args.env == "local":
        expected = config.get('expected_results', {})
        if args.eval_mode == "retrieval":
            print(f"  Expected P@1:  >{expected.get('retrieval_p1', 40)}%")
        else:
            print(f"  Expected EM:   >{expected.get('e2e_em', 30)}%")

    print("="*70)
    print()

    # Build command
    if args.env == "local":
        cmd = build_local_command(args.eval_mode, args.model, args.dataset, config)
    else:  # modal
        cmd = build_modal_command(args.eval_mode, args.model, args.dataset, config)

    if args.dry_run:
        print("🔍 DRY RUN - Would execute:")
        print(f"   {' '.join(cmd)}")
        print()
        return 0

    # Execute
    print(f"▶️  Starting {args.eval_mode} evaluation...\n")
    try:
        result = subprocess.run(cmd, check=True)
        print("\n✅ Evaluation completed successfully!")
        return result.returncode
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Evaluation failed with exit code {e.returncode}")
        return e.returncode
    except KeyboardInterrupt:
        print("\n⚠️  Evaluation interrupted by user")
        return 130


if __name__ == "__main__":
    sys.exit(main())
