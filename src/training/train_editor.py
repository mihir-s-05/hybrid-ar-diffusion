"""
Train Diffusion Editor - Masked diffusion model for block-level editing
Trains on wrong->right pairs to learn refinement
"""
import os
import json
import argparse
import random
from dataclasses import dataclass
from typing import List, Dict, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModel,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from tqdm import tqdm

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


@dataclass
class EditorTrainingConfig:
    """Configuration for diffusion editor training."""

    base_model: str = "GSAI-ML/LLaDA-8B-Base"
    training_data: str = "./data/wrong_right_pairs"
    output_dir: str = "./checkpoints/editor"

    # Training hyperparameters
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1e-5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01

    # Diffusion settings
    mask_ratio_min: float = 0.3
    mask_ratio_max: float = 0.7
    mask_token_id: int = 126336

    # Model settings
    max_length: int = 2048
    bf16: bool = True
    gradient_checkpointing: bool = True

    # Logging
    logging_steps: int = 10
    save_steps: int = 500
    report_to: str = "wandb"


class WrongRightDataset(Dataset):
    """Dataset for wrong->right training pairs."""

    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_length: int = 2048,
        mask_ratio_min: float = 0.3,
        mask_ratio_max: float = 0.7,
        mask_token_id: int = 126336,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mask_ratio_min = mask_ratio_min
        self.mask_ratio_max = mask_ratio_max
        self.mask_token_id = mask_token_id

        # Load data
        self.data = self._load_data(data_path)

    def _load_data(self, data_path: str) -> List[Dict]:
        """Load training pairs from disk."""
        pairs_file = os.path.join(data_path, "pairs.jsonl")

        if not os.path.exists(pairs_file):
            raise FileNotFoundError(f"Training data not found: {pairs_file}")

        data = []
        with open(pairs_file, "r") as f:
            for line in f:
                data.append(json.loads(line))

        print(f"Loaded {len(data)} training pairs")
        return data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        pair = self.data[idx]

        # Get wrong and right solutions
        prompt = pair["prompt"]
        wrong = pair["wrong_solution"]
        right = pair["right_solution"]

        # Format as: prompt + wrong -> right (masked diffusion objective)
        # We mask parts of the wrong solution and train to predict right

        # Tokenize prompt
        prompt_ids = self.tokenizer.encode(
            prompt, add_special_tokens=True, truncation=True
        )

        # Tokenize right solution (target)
        right_ids = self.tokenizer.encode(
            right, add_special_tokens=False, truncation=True
        )

        # Combine
        input_ids = prompt_ids + right_ids
        input_ids = input_ids[:self.max_length]

        # Create mask for diffusion training
        # Mask random portion of the solution part
        solution_start = len(prompt_ids)
        solution_length = len(input_ids) - solution_start

        mask_ratio = random.uniform(self.mask_ratio_min, self.mask_ratio_max)
        num_to_mask = max(1, int(solution_length * mask_ratio))

        # Random positions to mask (only in solution part)
        mask_positions = random.sample(
            range(solution_start, len(input_ids)),
            min(num_to_mask, solution_length),
        )

        # Create masked input
        masked_input_ids = input_ids.copy()
        for pos in mask_positions:
            masked_input_ids[pos] = self.mask_token_id

        # Labels: -100 for non-masked positions (don't compute loss)
        labels = [-100] * len(input_ids)
        for pos in mask_positions:
            labels[pos] = input_ids[pos]

        # Attention mask
        attention_mask = [1] * len(input_ids)

        # Pad to max length
        padding_length = self.max_length - len(input_ids)
        if padding_length > 0:
            masked_input_ids.extend([self.tokenizer.pad_token_id] * padding_length)
            labels.extend([-100] * padding_length)
            attention_mask.extend([0] * padding_length)

        return {
            "input_ids": torch.tensor(masked_input_ids),
            "attention_mask": torch.tensor(attention_mask),
            "labels": torch.tensor(labels),
        }


def train_editor(config: EditorTrainingConfig):
    """Train the diffusion editor model."""
    print(f"Loading tokenizer from {config.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(
        config.base_model, trust_remote_code=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model from {config.base_model}")
    model = AutoModel.from_pretrained(
        config.base_model,
        torch_dtype=torch.bfloat16 if config.bf16 else torch.float32,
        trust_remote_code=True,
    )

    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # Move to GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    print(f"Loading training data from {config.training_data}")
    dataset = WrongRightDataset(
        data_path=config.training_data,
        tokenizer=tokenizer,
        max_length=config.max_length,
        mask_ratio_min=config.mask_ratio_min,
        mask_ratio_max=config.mask_ratio_max,
        mask_token_id=config.mask_token_id,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config.per_device_train_batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    # Scheduler
    total_steps = len(dataloader) * config.num_train_epochs // config.gradient_accumulation_steps
    warmup_steps = int(total_steps * config.warmup_ratio)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # Initialize wandb
    if WANDB_AVAILABLE and config.report_to == "wandb":
        wandb.init(project="hybrid-ar-diffusion-editor", config=vars(config))

    # Training loop
    print("Starting training...")
    model.train()
    global_step = 0
    accumulation_steps = 0

    for epoch in range(config.num_train_epochs):
        epoch_loss = 0
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}")

        for batch in progress_bar:
            # Move batch to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # Forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            # Get logits
            if hasattr(outputs, "logits"):
                logits = outputs.logits
            else:
                logits = outputs[0]

            # Compute loss only on masked positions
            loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
            )

            loss = loss / config.gradient_accumulation_steps
            loss.backward()

            epoch_loss += loss.item() * config.gradient_accumulation_steps
            accumulation_steps += 1

            if accumulation_steps >= config.gradient_accumulation_steps:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                accumulation_steps = 0
                global_step += 1

                # Logging
                if global_step % config.logging_steps == 0:
                    avg_loss = epoch_loss / (progress_bar.n + 1)
                    progress_bar.set_postfix({"loss": f"{avg_loss:.4f}"})

                    if WANDB_AVAILABLE and config.report_to == "wandb":
                        wandb.log({
                            "loss": avg_loss,
                            "learning_rate": scheduler.get_last_lr()[0],
                            "epoch": epoch,
                            "global_step": global_step,
                        })

                # Save checkpoint
                if global_step % config.save_steps == 0:
                    checkpoint_dir = os.path.join(
                        config.output_dir, f"checkpoint-{global_step}"
                    )
                    os.makedirs(checkpoint_dir, exist_ok=True)
                    model.save_pretrained(checkpoint_dir)
                    tokenizer.save_pretrained(checkpoint_dir)
                    print(f"Saved checkpoint to {checkpoint_dir}")

    # Save final model
    os.makedirs(config.output_dir, exist_ok=True)
    model.save_pretrained(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    print(f"Saved final model to {config.output_dir}")

    if WANDB_AVAILABLE and config.report_to == "wandb":
        wandb.finish()

    print("Training complete!")
    return model


def main():
    parser = argparse.ArgumentParser(description="Train Diffusion Editor")
    parser.add_argument("--base_model", type=str, default="GSAI-ML/LLaDA-8B-Base")
    parser.add_argument("--training_data", type=str, default="./data/wrong_right_pairs")
    parser.add_argument("--output_dir", type=str, default="./checkpoints/editor")
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--mask_ratio_min", type=float, default=0.3)
    parser.add_argument("--mask_ratio_max", type=float, default=0.7)
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--report_to", type=str, default="wandb")

    args = parser.parse_args()

    config = EditorTrainingConfig(
        base_model=args.base_model,
        training_data=args.training_data,
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        mask_ratio_min=args.mask_ratio_min,
        mask_ratio_max=args.mask_ratio_max,
        bf16=args.bf16,
        report_to=args.report_to,
    )

    train_editor(config)


if __name__ == "__main__":
    main()
