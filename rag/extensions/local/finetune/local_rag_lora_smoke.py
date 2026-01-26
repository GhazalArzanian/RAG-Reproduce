#!/usr/bin/env python3
"""Local smoke test for RAG LoRA finetuning.

Runs a tiny training loop with a dummy retriever and toy data to validate the
training stack before spending Modal credits.
"""

import os

# Avoid libomp duplicate runtime aborts on macOS; safe for local smoke tests.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    RagRetriever,
    RagSequenceForGeneration,
    RagTokenForGeneration,
    RagTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)


def build_toy_dataset() -> Dataset:
    sources = [
        "What is the capital of France?",
        "Who wrote Hamlet?",
        "What is 2 + 2?",
        "What color is the daytime sky?",
    ]
    targets = [
        "Paris.",
        "William Shakespeare.",
        "4.",
        "Blue.",
    ]
    return Dataset.from_dict({"source": sources, "target": targets})


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    default_cache_dir = repo_root / "local" / "hf_cache"
    default_output_dir = repo_root / "local" / "finetune" / "smoke_out"

    parser = argparse.ArgumentParser(description="Local RAG LoRA smoke test.")
    parser.add_argument("--model-name", default="facebook/rag-token-nq")
    parser.add_argument("--cache-dir", default=str(default_cache_dir))
    parser.add_argument("--output-dir", default=str(default_output_dir))
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--n-docs", type=int, default=2)
    parser.add_argument("--max-input-length", type=int, default=64)
    parser.add_argument("--max-target-length", type=int, default=32)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    tokenizer = RagTokenizer.from_pretrained(
        args.model_name,
        cache_dir=args.cache_dir,
    )

    if "rag-token" in args.model_name.lower():
        model_class = RagTokenForGeneration
    else:
        model_class = RagSequenceForGeneration

    model = model_class.from_pretrained(
        args.model_name,
        cache_dir=args.cache_dir,
    )
    model.config.reduce_loss = True

    retriever = RagRetriever.from_pretrained(
        args.model_name,
        index_name="exact",
        use_dummy_dataset=True,
        cache_dir=args.cache_dir,
    )
    retriever.config.n_docs = args.n_docs
    model.config.n_docs = args.n_docs
    model.set_retriever(retriever)

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.1,
        target_modules=["q_proj", "v_proj", "k_proj", "out_proj", "fc1", "fc2"],
        modules_to_save=["lm_head"],
        inference_mode=False,
    )
    model.rag.generator = get_peft_model(model.rag.generator, lora_config)

    dataset = build_toy_dataset()

    def preprocess_function(examples):
        model_inputs = tokenizer(
            examples["source"],
            max_length=args.max_input_length,
            truncation=True,
            padding="max_length",
        )
        labels = tokenizer.generator(
            examples["target"],
            max_length=args.max_target_length,
            truncation=True,
            padding="max_length",
        )
        pad_token_id = tokenizer.generator.pad_token_id
        labels_ids = [
            [token if token != pad_token_id else -100 for token in seq]
            for seq in labels["input_ids"]
        ]
        model_inputs["labels"] = labels_ids
        return model_inputs

    dataset = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=["source", "target"],
        desc="Tokenizing toy dataset",
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=1e-4,
        fp16=False,
        bf16=False,
        logging_steps=1,
        report_to="none",
        eval_strategy="no",
        save_strategy="no",
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer.generator,
        model=model,
        padding=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )

    trainer.train()
    print("Smoke test complete.")


if __name__ == "__main__":
    main()
