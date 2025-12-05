"""
Train Process Reward Model - Step-level reward model training
Uses TRL's PRMTrainer for efficient training
"""
import os
import argparse
from dataclasses import dataclass, field
from typing import Optional

import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    TrainingArguments,
)

try:
    from trl import PRMConfig, PRMTrainer
    TRL_AVAILABLE = True
except ImportError:
    TRL_AVAILABLE = False

try:
    from datasets import load_dataset
    DATASETS_AVAILABLE = True
except ImportError:
    DATASETS_AVAILABLE = False


@dataclass
class PRMTrainingConfig:
    """Configuration for PRM training."""

    model_name_or_path: str = "Qwen/Qwen2.5-Math-7B"
    dataset_name: str = "trl-lib/math_shepherd"
    output_dir: str = "./checkpoints/prm"

    # Training hyperparameters
    num_train_epochs: int = 2
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01

    # Model settings
    max_length: int = 2048
    bf16: bool = True
    gradient_checkpointing: bool = True

    # Logging
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    report_to: str = "wandb"

    # Step token
    step_token: str = "<extra_0>"


def load_prm_dataset(dataset_name: str, tokenizer, step_token: str):
    """Load and preprocess PRM training dataset."""
    if not DATASETS_AVAILABLE:
        raise ImportError("datasets library required for training")

    dataset = load_dataset(dataset_name)

    def preprocess_function(examples):
        """Preprocess examples for PRM training."""
        processed = {
            "input_ids": [],
            "attention_mask": [],
            "labels": [],
        }

        for question, process, label in zip(
            examples.get("question", examples.get("input", [])),
            examples.get("process", examples.get("output", [])),
            examples.get("label", []),
        ):
            # Format: question + step_token-separated solution
            text = f"{question}\n{process}"

            # Tokenize
            encoding = tokenizer(
                text,
                truncation=True,
                max_length=2048,
                return_tensors="pt",
            )

            # Create labels based on step_token positions
            input_ids = encoding["input_ids"][0].tolist()
            labels = [-100] * len(input_ids)  # Ignore by default

            # Parse label string (e.g., "['+', '+', '-', '+']")
            if isinstance(label, str):
                import ast
                try:
                    label_list = ast.literal_eval(label)
                except Exception:
                    label_list = []
            else:
                label_list = label if label else []

            # Find step token positions and assign labels
            step_token_id = tokenizer.encode(step_token, add_special_tokens=False)
            if step_token_id:
                step_token_id = step_token_id[0]
                step_positions = [
                    i for i, tid in enumerate(input_ids) if tid == step_token_id
                ]

                for pos, lbl in zip(step_positions, label_list):
                    if pos < len(labels):
                        labels[pos] = 1 if lbl == "+" else 0

            processed["input_ids"].append(input_ids)
            processed["attention_mask"].append(encoding["attention_mask"][0].tolist())
            processed["labels"].append(labels)

        return processed

    # Process dataset
    tokenized_dataset = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing dataset",
    )

    return tokenized_dataset


def train_prm(config: PRMTrainingConfig):
    """Train the Process Reward Model."""
    if not TRL_AVAILABLE:
        raise ImportError("TRL library required for PRM training. Install with: pip install trl")

    print(f"Loading tokenizer from {config.model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model from {config.model_name_or_path}")
    model = AutoModelForTokenClassification.from_pretrained(
        config.model_name_or_path,
        num_labels=2,  # positive/negative
        torch_dtype=torch.bfloat16 if config.bf16 else torch.float32,
        trust_remote_code=True,
    )

    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    print(f"Loading dataset from {config.dataset_name}")
    dataset = load_prm_dataset(
        config.dataset_name,
        tokenizer,
        config.step_token,
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        bf16=config.bf16,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        eval_steps=config.eval_steps,
        evaluation_strategy="steps" if "validation" in dataset else "no",
        save_total_limit=3,
        report_to=config.report_to,
        remove_unused_columns=False,
    )

    # Initialize trainer
    trainer = PRMTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        tokenizer=tokenizer,
    )

    print("Starting training...")
    trainer.train()

    print(f"Saving model to {config.output_dir}")
    trainer.save_model()
    tokenizer.save_pretrained(config.output_dir)

    print("Training complete!")
    return trainer


def main():
    parser = argparse.ArgumentParser(description="Train Process Reward Model")
    parser.add_argument("--model_name_or_path", type=str, default="Qwen/Qwen2.5-Math-7B")
    parser.add_argument("--dataset_name", type=str, default="trl-lib/math_shepherd")
    parser.add_argument("--output_dir", type=str, default="./checkpoints/prm")
    parser.add_argument("--num_train_epochs", type=int, default=2)
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--report_to", type=str, default="wandb")

    args = parser.parse_args()

    config = PRMTrainingConfig(
        model_name_or_path=args.model_name_or_path,
        dataset_name=args.dataset_name,
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        bf16=args.bf16,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        report_to=args.report_to,
    )

    train_prm(config)


if __name__ == "__main__":
    main()
