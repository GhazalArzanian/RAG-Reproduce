#!/usr/bin/env python3
"""Ultra-low-cost RAG LoRA finetuning on Modal.

This module provides cost-efficient finetuning of RAG models using LoRA
(Low-Rank Adaptation) on Modal's cloud infrastructure.

Cost estimate: ~$1-2 per 5K samples (1 epoch on T4 GPU)

Usage:
    # Upload training data
    modal run modal_lora_finetune.py::upload_training_data

    # Run finetuning
    modal run modal_lora_finetune.py::finetune_rag_lora \
        --data-dir /data/msmarco_subset \
        --epochs 1 \
        --lora-rank 16

    # Download checkpoint
    modal volume get rag-checkpoints /rag-lora-msmarco ./checkpoints/
"""

import modal
from pathlib import Path
from typing import List

# Constants for FAISS index location
INDEX_PATH_FILENAME = "wiki_dpr_compressed.faiss.path"
WIKI_DPR_CONFIG_PREFIX = "psgs_w100.nq.compressed"

# Initialize Modal app
app = modal.App("rag-lora-finetune")

# Volumes for data persistence
data_volume = modal.Volume.from_name("rag-finetune-data", create_if_missing=True)
checkpoints_volume = modal.Volume.from_name("rag-checkpoints", create_if_missing=True)
hf_cache_volume = modal.Volume.from_name("hf-model-cache", create_if_missing=True)
wiki_dpr_volume = modal.Volume.from_name("wiki-dpr-dataset", create_if_missing=False)

# Container image with LoRA dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install([
        "torch>=2.0.0",
        "transformers>=4.35.0",
        "peft>=0.7.0",  # LoRA library
        "datasets==3.6.0",  # Pin to avoid API changes
        "accelerate>=0.25.0",
        "bitsandbytes>=0.41.0",
        "sacrebleu",
        "rouge-score",
        "tqdm",
        "sentencepiece",  # For tokenizer
        "faiss-cpu",  # For retriever
    ])
)


# Helper functions for FAISS index loading (from modal_rag_eval.py)
def find_wiki_dpr_config_dirs(cache_dir: Path) -> List[Path]:
    """Find cached wiki_dpr config directories (including fingerprinted variants)."""
    root = cache_dir / "facebook___wiki_dpr"
    if not root.exists():
        return []
    return sorted(root.glob(f"{WIKI_DPR_CONFIG_PREFIX}*"))


def resolve_prebuilt_faiss_index_path(cache_dir: Path) -> Path:
    """Locate the prebuilt compressed FAISS index path in the dataset cache."""
    path_file = cache_dir / INDEX_PATH_FILENAME
    if path_file.exists():
        cached = Path(path_file.read_text().strip())
        if cached.exists():
            return cached

    search_roots = find_wiki_dpr_config_dirs(cache_dir)
    if not search_roots:
        raise FileNotFoundError(
            "Compressed wiki_dpr cache not found. Run extensions/modal/modal_rag_eval.py::setup_all first."
        )

    candidates = []
    for root in search_roots:
        candidates.extend(root.rglob("*.faiss"))
    if not candidates:
        raise FileNotFoundError(
            "Prebuilt FAISS index not found in cache. Re-run extensions/modal/modal_rag_eval.py::setup_all."
        )

    candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
    index_path = candidates[0]
    path_file.write_text(str(index_path))
    return index_path


@app.function(
    image=image,
    gpu="T4",  # 16GB VRAM, ~$0.50/hr
    volumes={
        "/training_data": data_volume,
        "/checkpoints": checkpoints_volume,
        "/root/.cache/huggingface": hf_cache_volume,
        "/data": wiki_dpr_volume,  # Mount at /data to match evaluation script
    },
    timeout=7200,  # 2 hours
    memory=49152,  # 48GB RAM (needed for wiki_dpr + training)
)
def finetune_rag_lora(
    data_dir: str = "/training_data/msmarco_subset",
    output_dir: str = "/checkpoints/rag-lora-msmarco",
    model_name: str = "facebook/rag-sequence-nq",
    lora_rank: int = 16,
    lora_alpha: int = 32,
    epochs: int = 1,
    batch_size: int = 2,
    learning_rate: float = 1e-4,
    gradient_accumulation: int = 8,
    max_input_length: int = 128,
    max_target_length: int = 64,
):
    """
    Finetune RAG model with LoRA on minimal data.

    This function applies LoRA (Low-Rank Adaptation) to the BART generator
    component of RAG, keeping the retriever frozen. This dramatically reduces
    memory requirements and training time.

    Args:
        data_dir: Path to training data (must contain train/val/test .source/.target)
        output_dir: Where to save checkpoints
        model_name: Base RAG model to finetune
        lora_rank: LoRA rank (lower = fewer params, faster training)
        lora_alpha: LoRA scaling factor
        epochs: Number of training epochs
        batch_size: Per-device batch size
        learning_rate: Learning rate
        gradient_accumulation: Steps to accumulate gradients (effective batch = batch_size * this)
        max_input_length: Max input sequence length
        max_target_length: Max target sequence length

    Returns:
        Dictionary with training results
    """
    import os
    import torch
    from pathlib import Path
    from transformers import (
        RagTokenizer,
        RagSequenceForGeneration,
        TrainingArguments,
        Trainer,
        DataCollatorForSeq2Seq,
    )
    from peft import LoraConfig, get_peft_model, TaskType
    from datasets import Dataset

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HOME"] = "/root/.cache/huggingface"

    print("=" * 80)
    print("RAG LoRA Finetuning")
    print("=" * 80)
    print(f"Model: {model_name}")
    print(f"Data: {data_dir}")
    print(f"Output: {output_dir}")
    print(f"LoRA rank: {lora_rank}, alpha: {lora_alpha}")
    print(f"Epochs: {epochs}, Batch: {batch_size}x{gradient_accumulation} = {batch_size * gradient_accumulation}")
    print(f"Learning rate: {learning_rate}")
    print("=" * 80)
    print("")

    # Load data
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    print("Loading training data...")
    train_sources = (data_path / "train.source").read_text().strip().split("\n")
    train_targets = (data_path / "train.target").read_text().strip().split("\n")
    val_sources = (data_path / "val.source").read_text().strip().split("\n")
    val_targets = (data_path / "val.target").read_text().strip().split("\n")

    print(f"  Train: {len(train_sources)} examples")
    print(f"  Val: {len(val_sources)} examples")
    print("")

    # Load model and tokenizer
    print("Loading RAG model and tokenizer...")
    tokenizer = RagTokenizer.from_pretrained(
        model_name,
        cache_dir="/root/.cache/huggingface"
    )

    # Auto-detect model class based on model name
    from transformers import RagTokenForGeneration
    if "rag-token" in model_name.lower():
        model_class = RagTokenForGeneration
        print("  Using RagTokenForGeneration")
    else:
        model_class = RagSequenceForGeneration
        print("  Using RagSequenceForGeneration")

    model = model_class.from_pretrained(
        model_name,
        cache_dir="/root/.cache/huggingface",
        torch_dtype=torch.float32,
    )
    # RAG defaults to unreduced loss; Trainer expects a scalar for backward().
    model.config.reduce_loss = True
    print("  Model loaded")
    print("")

    # Set up retriever
    print("Setting up retriever...")
    from transformers import RagRetriever
    from datasets import load_from_disk
    from pathlib import Path
    import time

    # Load wiki_dpr dataset from volume (matches evaluation script path)
    print("  Loading wiki_dpr dataset...")
    wiki_cache = Path("/data/wiki_dpr_concatenated")
    if not wiki_cache.exists():
        raise FileNotFoundError(
            f"Wiki DPR dataset not found at {wiki_cache}. "
            "Run extensions/modal/modal_rag_eval.py::setup_all first to download the dataset."
        )

    indexed_dataset = load_from_disk(str(wiki_cache))
    print(f"  Loaded {len(indexed_dataset):,} passages")

    # Attach the pre-built FAISS index (reuse from Phase A)
    print("  Attaching FAISS index...")
    index_path = resolve_prebuilt_faiss_index_path(Path("/data"))
    print(f"  Loading index from: {index_path}")
    start_time = time.time()
    indexed_dataset.load_faiss_index("embeddings", str(index_path))
    elapsed = time.time() - start_time
    print(f"  ✓ FAISS index loaded in {elapsed:.1f}s")

    # Initialize retriever with indexed dataset
    print("  Initializing retriever...")
    retriever = RagRetriever.from_pretrained(
        model_name,
        indexed_dataset=indexed_dataset,
        index_name="custom",
    )
    model.set_retriever(retriever)
    print("  Retriever configured")
    print("")

    # Configure LoRA for the generator (BART)
    print("Configuring LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.1,
        target_modules=["q_proj", "v_proj", "k_proj", "out_proj", "fc1", "fc2"],
        modules_to_save=["lm_head"],  # Keep output layer trainable
        inference_mode=False,
    )

    # Apply LoRA only to generator, not retriever
    print("  Applying LoRA to generator...")
    model.rag.generator = get_peft_model(model.rag.generator, lora_config)

    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_pct = 100 * trainable_params / total_params

    print(f"  Trainable params: {trainable_params:,} / {total_params:,} ({trainable_pct:.2f}%)")
    print(f"  Memory savings: ~{100 - trainable_pct:.0f}% compared to full finetuning")
    print("")

    # Prepare datasets
    print("Preparing datasets...")

    def preprocess_function(examples):
        """Tokenize inputs and targets."""
        # Tokenize questions
        model_inputs = tokenizer(
            examples["source"],
            max_length=max_input_length,
            truncation=True,
            padding="max_length",
        )

        # Tokenize answers using generator tokenizer
        labels = tokenizer.generator(
            examples["target"],
            max_length=max_target_length,
            truncation=True,
            padding="max_length",
        )

        model_inputs["labels"] = labels["input_ids"]

        return model_inputs

    train_dataset = Dataset.from_dict({"source": train_sources, "target": train_targets})
    val_dataset = Dataset.from_dict({"source": val_sources, "target": val_targets})

    train_dataset = train_dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=["source", "target"],
        desc="Tokenizing train set"
    )
    val_dataset = val_dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=["source", "target"],
        desc="Tokenizing val set"
    )

    print(f"  Train dataset: {len(train_dataset)} examples")
    print(f"  Val dataset: {len(val_dataset)} examples")
    print("")

    # Training arguments
    print("Configuring training...")

    # Calculate steps per epoch for proper eval/save intervals
    effective_batch_size = batch_size * gradient_accumulation
    steps_per_epoch = len(train_dataset) // effective_batch_size
    eval_steps = max(steps_per_epoch // 2, 10)  # Evaluate ~2x per epoch, minimum 10
    save_steps = eval_steps  # Save at same intervals as eval

    print(f"  Steps per epoch: {steps_per_epoch}")
    print(f"  Eval/save every: {eval_steps} steps")
    print("")

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation,
        learning_rate=learning_rate,
        weight_decay=0.01,
        fp16=True,  # Mixed precision for speed
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_steps=save_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",  # Disable wandb/tensorboard
        warmup_steps=min(steps_per_epoch, 50),  # Warmup for first epoch max
        dataloader_num_workers=0,  # Disable workers to avoid pickling issues
    )

    # Data collator - use generator tokenizer (has pad method)
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer.generator,
        model=model,
        padding=True,
    )

    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    print("Starting training...")
    print("")

    # Train
    train_result = trainer.train()

    print("")
    print("=" * 80)
    print("Training complete!")
    print("=" * 80)
    print(f"Final train loss: {train_result.training_loss:.4f}")
    print(f"Training time: {train_result.metrics['train_runtime']:.2f}s")
    print("")

    # Save LoRA weights
    print("Saving model...")
    output_path = Path(output_dir)
    lora_path = output_path / "lora_weights"
    lora_path.mkdir(parents=True, exist_ok=True)

    model.rag.generator.save_pretrained(str(lora_path))
    tokenizer.save_pretrained(str(output_path / "tokenizer"))

    # Save training metadata
    import json
    metadata = {
        "base_model": model_name,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "epochs": epochs,
        "train_samples": len(train_sources),
        "val_samples": len(val_sources),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "final_loss": train_result.training_loss,
        "training_time_seconds": train_result.metrics['train_runtime'],
    }

    with open(output_path / "training_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"  LoRA weights: {lora_path}")
    print(f"  Tokenizer: {output_path / 'tokenizer'}")
    print(f"  Metadata: {output_path / 'training_metadata.json'}")
    print("")

    # Commit volumes
    print("Committing volumes...")
    checkpoints_volume.commit()
    print("  Checkpoints volume committed")
    print("")

    print("✓ Finetuning complete!")
    print("")
    print("Next steps:")
    print(f"  1. Download checkpoint: modal volume get rag-checkpoints {output_dir} ./checkpoints/")
    print("  2. Evaluate model: modal run modal_lora_finetune.py::evaluate_lora")

    return metadata


@app.local_entrypoint()
def upload_training_data(local_dir: str = "extensions/data/msmarco_subset"):
    """
    Upload prepared training data to Modal volume.

    Args:
        local_dir: Local directory containing train/val/test .source/.target files
    """
    from pathlib import Path

    local_path = Path(local_dir)
    if not local_path.exists():
        raise FileNotFoundError(
            f"Training data not found at {local_path}\n"
            "Run prepare_msmarco_subset.py first!"
        )

    # Check for required files
    required_files = [
        "train.source", "train.target",
        "val.source", "val.target",
        "test.source", "test.target"
    ]

    missing = [f for f in required_files if not (local_path / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required files: {missing}\n"
            "Expected format: train/val/test .source/.target"
        )

    files = list(local_path.glob("*"))
    print(f"Uploading {len(files)} files from {local_path} to Modal...")
    print("")

    for f in files:
        print(f"  {f.name}")

    print("")

    # Upload with batch upload for efficiency
    remote_dir = f"/{local_path.name}"

    with data_volume.batch_upload() as batch:
        for f in files:
            remote_path = f"{remote_dir}/{f.name}"
            batch.put_file(str(f), remote_path)

    print(f"✓ Upload complete! Data available at: {remote_dir}")
    print("")
    print("Next step:")
    print("  modal run modal_lora_finetune.py::finetune_rag_lora \\")
    print(f"    --data-dir {remote_dir}")
