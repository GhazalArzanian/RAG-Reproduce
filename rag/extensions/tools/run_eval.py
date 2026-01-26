#!/usr/bin/env python3
"""Unified evaluation entry point for local and Modal environments.

This wrapper provides a simple interface to switch between local subset evaluation
and Modal full-dataset evaluation with explicit cost estimates and validation.

Usage:
    # Local evaluation (free, subset)
    python extensions/tools/run_eval.py --env local --eval-mode retrieval
    python extensions/tools/run_eval.py --env local --eval-mode e2e

    # Modal evaluation (paid, full dataset)
    python extensions/tools/run_eval.py --env modal --eval-mode retrieval
    python extensions/tools/run_eval.py --env modal --eval-mode e2e

    # Dry run (show what would execute)
    python extensions/tools/run_eval.py --env local --eval-mode e2e --dry-run
"""

import argparse
import os
import sys
import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
EXT_DIR = ROOT_DIR / "extensions"

def load_config(env):
    """Load environment-specific configuration."""
    try:
        import yaml
    except ImportError:
        print("❌ PyYAML not installed. Run: pip install pyyaml")
        sys.exit(1)

    config_path = EXT_DIR / "config" / f"{env}.yaml"
    if not config_path.exists():
        print(f"❌ Config not found: {config_path}")
        print("Available configs should be in extensions/config/ directory")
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
            print("Run: ./extensions/local/download/download_wiki_dpr.sh --index_name exact")
            return False

        # Check if cache has data (look in subdirectories too)
        has_data = (
            any(cache_dir.glob("*.arrow")) or
            any(cache_dir.glob("*/*.arrow")) or
            any(cache_dir.glob("wiki_dpr*"))
        )

        if not has_data:
            print(f"❌ Dataset cache is empty: {cache_dir}")
            print("Run: ./extensions/local/download/download_wiki_dpr.sh --index_name exact")
            print("\nNote: This is a one-time setup.")
            print("  - Subset (recommended for local): ~4-6GB, 10-20 minutes")
            print("  - Full dataset (Modal uses this): ~70GB, 1-2 hours")
            print("  - FAISS index: +6GB, 5-10 minutes")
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


def get_dataset_paths(dataset_name, config, eval_mode):
    """Resolve dataset file paths from config or default locations."""
    # Check if custom dataset defined in config
    if 'datasets' in config and dataset_name in config['datasets']:
        dataset_config = config['datasets'][dataset_name]
        evaluation_set = Path(dataset_config['questions_file'])
        if eval_mode == "retrieval":
            gold_data_path = Path(dataset_config['gold_pages_file'])
        else:  # e2e
            gold_data_path = Path(dataset_config['gold_answers_file'])
        return evaluation_set, gold_data_path

    # Default DPR dataset paths
    dpr_data_dir = EXT_DIR / "local" / "data" / "dpr_data"
    evaluation_set = dpr_data_dir / f"{dataset_name}.questions"

    if eval_mode == "retrieval":
        gold_data_path = dpr_data_dir / f"{dataset_name}.pages"
    else:  # e2e
        gold_data_path = dpr_data_dir / f"{dataset_name}.answers_qa"

    return evaluation_set, gold_data_path


def build_local_command(eval_mode, model, dataset, config):
    """Build command for local evaluation."""
    # Use eval_rag_subset.py for local (has subset dataset support)
    script = str(EXT_DIR / "tools" / "eval_rag_subset.py")

    # Get dataset paths (supports custom datasets from config)
    evaluation_set, gold_data_path = get_dataset_paths(dataset, config, eval_mode)

    # Load parameters from config
    batch_size = config['evaluation'][eval_mode]['batch_size']
    seed = config['evaluation']['e2e'].get('seed', 42)
    min_length = config['evaluation']['e2e'].get('min_length', 5)
    max_length = config['evaluation']['e2e'].get('max_length', 50)
    num_beams = config['evaluation']['e2e'].get('num_beams', 4)

    predictions_dir = Path(os.environ.get("RAG_PREDICTIONS_DIR", ROOT_DIR))
    predictions_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = predictions_dir / f"predictions_{eval_mode}_local.txt"

    cmd = [
        "python", script,
        "--model_name_or_path", model,
        "--eval_mode", eval_mode,
        "--evaluation_set", str(evaluation_set),
        "--gold_data_path", str(gold_data_path),
        "--eval_batch_size", str(batch_size),
        "--predictions_path", str(predictions_path),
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
        "modal", "run", f"{EXT_DIR / 'modal' / 'modal_rag_eval.py'}::{function_name}",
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


def confirm_modal_execution(cost_estimate):
    """Require explicit confirmation before spending Modal credits."""
    import sys

    # Non-interactive mode (CI/scripts), proceed without confirmation
    if not sys.stdin.isatty():
        return True

    print("\n" + "="*70)
    print("⚠️  MODAL EXECUTION WARNING")
    print("="*70)
    print(f"  This will cost approximately {cost_estimate} in Modal credits")
    print("  Local testing is FREE. Have you tested locally first?")
    print("="*70)

    response = input("\nType 'yes' to proceed with Modal execution: ")
    return response.lower() in ['yes', 'y']


def main():
    parser = argparse.ArgumentParser(
        description="Unified RAG evaluation entry point",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Local subset evaluation (free, fast iteration)
  python extensions/tools/run_eval.py --env local --eval-mode retrieval
  python extensions/tools/run_eval.py --env local --eval-mode e2e

  # Modal full evaluation (paid, complete dataset)
  python extensions/tools/run_eval.py --env modal --eval-mode retrieval
  python extensions/tools/run_eval.py --env modal --eval-mode e2e

  # Dry run to see what would execute
  python extensions/tools/run_eval.py --env local --eval-mode e2e --dry-run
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

    # Validate environment (skip for dry-run)
    if not args.dry_run:
        print(f"\nValidating {args.env} environment setup...")
        if not validate_environment(args.env, config):
            print("\n❌ Environment validation failed!")
            sys.exit(1)
    else:
        print("\n⚠️  Skipping environment validation (dry-run mode)")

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

    # Confirm Modal execution (costs money!)
    if args.env == "modal":
        if not confirm_modal_execution(cost):
            print("\n⚠️  Modal execution cancelled by user")
            return 0

    # Execute
    print(f"▶️  Starting {args.eval_mode} evaluation...\n")
    exec_env = None
    if args.env == "local":
        exec_env = os.environ.copy()
        exec_env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        exec_env.setdefault("OMP_NUM_THREADS", "1")
        exec_env.setdefault("MKL_NUM_THREADS", "1")
        dataset_cfg = config.get("dataset", {})
        cache_dir = dataset_cfg.get("cache_dir")
        if cache_dir:
            exec_env["HF_DATASETS_CACHE"] = str(Path(cache_dir).resolve())
        num_files = dataset_cfg.get("wiki_dpr_num_files")
        if num_files is not None:
            exec_env["WIKI_DPR_NUM_FILES"] = str(num_files)

    try:
        result = subprocess.run(cmd, check=True, env=exec_env)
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
