# Metrics Capture - Complete Addendum

**Purpose**: Ensure ALL finetuning and evaluation metrics are saved for presentation

---

## What's Already Captured ✅

### Finetuning Metrics (Saved to Modal volume)
- `training_metadata.json` - Final loss, training time, params
- `trainer_state.json` - Full loss history (train & validation per step)
- `checkpoint-*/` - Model checkpoints at save intervals

### Evaluation Metrics (Saved locally)
- `msmarco_pretrained_predictions.txt` - Baseline predictions
- `msmarco_finetuned_predictions.txt` - Finetuned predictions
- `msmarco_comparison.json` - Before/after comparison

---

## CRITICAL: Download Training Logs

**Add this step after finetuning completes** (Step 2.4):

```bash
# Download checkpoint AND training logs
modal volume get rag-checkpoints /rag-lora-msmarco ./checkpoints/rag-lora-msmarco

# Verify training logs exist
ls -lh checkpoints/rag-lora-msmarco/
# Should show:
#   - training_metadata.json   (final summary)
#   - trainer_state.json       (full history) ← CRITICAL for loss curves
#   - lora_weights/            (model)
```

**If `trainer_state.json` is missing**, the training logs are in the checkpoint subdirectories:

```bash
# Check checkpoints
ls -lh checkpoints/rag-lora-msmarco/checkpoint-*/

# Find the best checkpoint (usually last or best)
cat checkpoints/rag-lora-msmarco/checkpoint-*/trainer_state.json
```

---

## Additional Step: Visualize Training Curves

### Create Visualization Script

```bash
cat > plot_training_curves.py << 'EOF'
#!/usr/bin/env python3
"""Plot training curves from trainer_state.json."""

import json
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
mpl.rcParams['figure.dpi'] = 300


def plot_training_curves(trainer_state_file: Path, output_file: Path):
    """Plot training and validation loss curves."""

    # Load trainer state
    with open(trainer_state_file) as f:
        state = json.load(f)

    # Extract log history
    log_history = state['log_history']

    # Separate train and eval logs
    train_steps = []
    train_losses = []
    eval_steps = []
    eval_losses = []

    for entry in log_history:
        if 'loss' in entry:
            train_steps.append(entry['step'])
            train_losses.append(entry['loss'])
        if 'eval_loss' in entry:
            eval_steps.append(entry['step'])
            eval_losses.append(entry['eval_loss'])

    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot training loss
    if train_steps:
        ax.plot(train_steps, train_losses, label='Training Loss',
                color='#2E86AB', linewidth=2, alpha=0.8)

    # Plot validation loss
    if eval_steps:
        ax.plot(eval_steps, eval_losses, label='Validation Loss',
                color='#A23B72', linewidth=2, marker='o', markersize=6)

    # Labels and formatting
    ax.set_xlabel('Training Steps', fontsize=14)
    ax.set_ylabel('Loss', fontsize=14)
    ax.set_title('MS-MARCO LoRA Finetuning Loss Curves\n(RAG-Token, 3 epochs, 509 samples)',
                 fontsize=16, pad=20)
    ax.legend(loc='best', fontsize=12, frameon=True, shadow=True)
    ax.grid(True, alpha=0.3)

    # Save
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.savefig(output_file.with_suffix('.pdf'), bbox_inches='tight')

    print(f"✓ Saved training curves to {output_file}")
    print(f"✓ Saved PDF to {output_file.with_suffix('.pdf')}")

    # Print summary
    print()
    print("Training Summary:")
    print(f"  Initial training loss: {train_losses[0]:.4f}")
    print(f"  Final training loss: {train_losses[-1]:.4f}")
    print(f"  Loss reduction: {train_losses[0] - train_losses[-1]:.4f}")
    if eval_losses:
        print(f"  Final validation loss: {eval_losses[-1]:.4f}")
    print(f"  Total steps: {train_steps[-1]}")

    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot training curves")
    parser.add_argument(
        "--trainer-state",
        type=Path,
        default=Path("checkpoints/rag-lora-msmarco/trainer_state.json"),
        help="Path to trainer_state.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("extensions/results/msmarco_training_curves.png"),
        help="Output plot file",
    )

    args = parser.parse_args()

    if not args.trainer_state.exists():
        print(f"❌ Error: {args.trainer_state} not found")
        print()
        print("Make sure to download training logs from Modal:")
        print("  modal volume get rag-checkpoints /rag-lora-msmarco ./checkpoints/rag-lora-msmarco")
        exit(1)

    plot_training_curves(args.trainer_state, args.output)
EOF

chmod +x plot_training_curves.py
```

### Generate Training Curves

```bash
# After downloading checkpoint (Step 2.4), run:
python plot_training_curves.py \
    --trainer-state checkpoints/rag-lora-msmarco/trainer_state.json \
    --output extensions/results/msmarco_training_curves.png
```

**Output**:
- `msmarco_training_curves.png` - Loss curves visualization
- `msmarco_training_curves.pdf` - Vector format for slides

---

## Enhanced Evaluation Metrics

### Modify eval_rag.py to save JSON metrics

Currently `eval_rag.py` saves metrics in the predictions file. Let's also save structured JSON:

```bash
cat > save_eval_metrics.py << 'EOF'
#!/usr/bin/env python3
"""Extract metrics from eval_rag.py output and save as JSON."""

import re
import json
import argparse
from pathlib import Path


def extract_metrics(predictions_file: Path):
    """Extract EM and F1 from predictions file."""

    content = predictions_file.read_text()

    # Try multiple patterns
    em_match = re.search(r'exact_match[:\s]+([\d.]+)', content, re.IGNORECASE)
    f1_match = re.search(r'f1[:\s]+([\d.]+)', content, re.IGNORECASE)

    if not em_match or not f1_match:
        # Try alternative pattern
        em_match = re.search(r'EM[:\s]+([\d.]+)', content, re.IGNORECASE)
        f1_match = re.search(r'F1[:\s]+([\d.]+)', content, re.IGNORECASE)

    em = float(em_match.group(1)) if em_match else None
    f1 = float(f1_match.group(1)) if f1_match else None

    return em, f1


def save_metrics(predictions_file: Path, output_file: Path, model_name: str):
    """Save metrics to JSON."""

    em, f1 = extract_metrics(predictions_file)

    metrics = {
        "model": model_name,
        "predictions_file": str(predictions_file),
        "exact_match": em,
        "f1_score": f1,
    }

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(metrics, indent=2))

    print(f"✓ Saved metrics to {output_file}")
    print(f"  EM: {em}%")
    print(f"  F1: {f1}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-name", required=True)

    args = parser.parse_args()
    save_metrics(args.predictions, args.output, args.model_name)
EOF

chmod +x save_eval_metrics.py
```

### Save Evaluation Metrics (Add after Steps 2.6 and 2.7)

```bash
# After baseline evaluation (Step 2.6)
python save_eval_metrics.py \
    --predictions extensions/results/msmarco_pretrained_predictions.txt \
    --output extensions/results/msmarco_pretrained_metrics.json \
    --model-name "RAG-Token (pre-trained, zero-shot)"

# After finetuned evaluation (Step 2.7)
python save_eval_metrics.py \
    --predictions extensions/results/msmarco_finetuned_predictions.txt \
    --output extensions/results/msmarco_finetuned_metrics.json \
    --model-name "RAG-Token (LoRA finetuned, 3 epochs)"
```

---

## Complete Results Package

**After all steps, you'll have**:

### 1. Finetuning Artifacts
```
checkpoints/rag-lora-msmarco/
├── training_metadata.json       # Final summary
├── trainer_state.json           # Full loss history
├── lora_weights/                # LoRA checkpoint
│   ├── adapter_config.json
│   └── adapter_model.bin
└── tokenizer/                   # Tokenizer files
```

### 2. Evaluation Results
```
extensions/results/
├── msmarco_pretrained_predictions.txt      # Baseline predictions
├── msmarco_pretrained_metrics.json         # Baseline EM/F1
├── msmarco_finetuned_predictions.txt       # Finetuned predictions
├── msmarco_finetuned_metrics.json          # Finetuned EM/F1
├── msmarco_comparison.json                 # Before/after comparison
└── msmarco_training_curves.png             # Loss curves visualization
```

### 3. For Presentation

**Slide: "MS-MARCO Finetuning Results"**

**Content**:
- Training curves plot (`msmarco_training_curves.png`)
- Before/after table from `msmarco_comparison.json`
- Training efficiency metrics from `training_metadata.json`

**Key Metrics to Show**:
1. **Training efficiency**:
   - Trainable params: ~1M / 400M (0.25%)
   - Training time: ~90 minutes
   - Cost: ~$1.00

2. **Performance improvement**:
   - Pre-trained (zero-shot): X% EM
   - Finetuned (3 epochs): Y% EM
   - Improvement: +Z% EM

3. **Loss curves**:
   - Show training converged
   - Validation loss improved
   - No overfitting

---

## Updated Step 2.8: Complete Analysis

Replace the comparison script with this enhanced version:

```bash
cat > analyze_msmarco_complete.py << 'EOF'
#!/usr/bin/env python3
"""Complete MS-MARCO finetuning analysis."""

import json
from pathlib import Path


def load_json(file_path):
    """Load JSON file."""
    return json.loads(Path(file_path).read_text())


def analyze_complete():
    """Generate complete MS-MARCO analysis."""

    print("=" * 80)
    print("MS-MARCO FINETUNING - COMPLETE ANALYSIS")
    print("=" * 80)
    print()

    # Load all results
    training_meta = load_json("checkpoints/rag-lora-msmarco/training_metadata.json")
    pretrained_metrics = load_json("extensions/results/msmarco_pretrained_metrics.json")
    finetuned_metrics = load_json("extensions/results/msmarco_finetuned_metrics.json")

    # Training efficiency
    print("1. TRAINING EFFICIENCY")
    print("-" * 80)
    print(f"  Trainable parameters: {training_meta['trainable_params']:,} / {training_meta['total_params']:,}")
    pct = 100 * training_meta['trainable_params'] / training_meta['total_params']
    print(f"  Percentage: {pct:.2f}%")
    print(f"  Training time: {training_meta['training_time_seconds']:.0f}s ({training_meta['training_time_seconds']/60:.1f} min)")
    print(f"  Final loss: {training_meta['final_loss']:.4f}")
    print(f"  Training samples: {training_meta['train_samples']}")
    print()

    # Performance comparison
    print("2. PERFORMANCE COMPARISON")
    print("-" * 80)
    pre_em = pretrained_metrics['exact_match']
    pre_f1 = pretrained_metrics['f1_score']
    ft_em = finetuned_metrics['exact_match']
    ft_f1 = finetuned_metrics['f1_score']

    print(f"  {'Model':<30} {'EM':<10} {'F1':<10}")
    print(f"  {'-'*50}")
    print(f"  {'Pre-trained (zero-shot)':<30} {pre_em:>6.2f}%   {pre_f1:>6.2f}%")
    print(f"  {'Finetuned (3 epochs)':<30} {ft_em:>6.2f}%   {ft_f1:>6.2f}%")
    print(f"  {'-'*50}")
    print(f"  {'Improvement':<30} {ft_em - pre_em:>+6.2f}%   {ft_f1 - pre_f1:>+6.2f}%")
    print()

    # Summary
    print("3. SUMMARY")
    print("-" * 80)
    improvement_pct = ((ft_em / pre_em) - 1) * 100
    print(f"  LoRA finetuning with {training_meta['train_samples']} samples:")
    print(f"    - Improved EM by {ft_em - pre_em:.2f} points ({improvement_pct:+.1f}%)")
    print(f"    - Used only {pct:.2f}% trainable parameters")
    print(f"    - Completed in {training_meta['training_time_seconds']/60:.1f} minutes")
    print(f"    - Cost: ~$1.00 (T4 GPU)")
    print()

    # Save complete summary
    summary = {
        "training": training_meta,
        "evaluation": {
            "pretrained": pretrained_metrics,
            "finetuned": finetuned_metrics,
            "improvement": {
                "em": ft_em - pre_em,
                "f1": ft_f1 - pre_f1,
                "em_relative_pct": improvement_pct
            }
        }
    }

    output_file = Path("extensions/results/msmarco_complete_analysis.json")
    output_file.write_text(json.dumps(summary, indent=2))

    print(f"✓ Complete analysis saved to {output_file}")
    print("=" * 80)


if __name__ == "__main__":
    try:
        analyze_complete()
    except FileNotFoundError as e:
        print(f"❌ Error: Missing file - {e}")
        print()
        print("Make sure you've completed all steps:")
        print("  1. Downloaded checkpoint with training logs")
        print("  2. Saved evaluation metrics for both models")
        exit(1)
EOF

chmod +x analyze_msmarco_complete.py
```

**Run complete analysis**:
```bash
python analyze_msmarco_complete.py
```

---

## Final Checklist

After completing all MS-MARCO steps, verify you have:

- [ ] `training_metadata.json` (training summary)
- [ ] `trainer_state.json` (loss history)
- [ ] `msmarco_training_curves.png` (loss curves plot)
- [ ] `msmarco_pretrained_metrics.json` (baseline metrics)
- [ ] `msmarco_finetuned_metrics.json` (finetuned metrics)
- [ ] `msmarco_comparison.json` (simple comparison)
- [ ] `msmarco_complete_analysis.json` (full analysis)

**All 7 files = Complete metrics package for presentation! ✅**

---

## Cost: Still $2.50 Total

These additions are **FREE** (local scripts only):
- Training curves visualization
- Metrics extraction
- Complete analysis

No additional Modal costs!
