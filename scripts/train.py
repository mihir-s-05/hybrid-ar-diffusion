#!/usr/bin/env python
"""
Cross-platform training script for PRM and Editor models.

Usage:
    python scripts/train.py prm          # Train PRM
    python scripts/train.py editor       # Train Diffusion Editor
    python scripts/train.py all          # Train both
"""
import argparse
import subprocess
import sys
from pathlib import Path


def run_command(cmd: list, description: str) -> bool:
    """Run a command and return success status."""
    print(f"\n{'='*50}")
    print(f"Running: {description}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*50}\n")

    result = subprocess.run(cmd, cwd=Path(__file__).parent.parent)
    return result.returncode == 0


def train_prm(args):
    """Train the Process Reward Model."""
    cmd = [
        sys.executable, "-m", "src.training.train_prm",
        "--model_name_or_path", args.prm_base_model,
        "--output_dir", str(args.output_dir / "prm"),
        "--dataset_name", args.prm_dataset,
        "--learning_rate", str(args.learning_rate),
        "--num_train_epochs", str(args.epochs),
        "--per_device_train_batch_size", str(args.batch_size),
        "--gradient_accumulation_steps", str(args.gradient_accumulation_steps),
        "--warmup_ratio", str(args.warmup_ratio),
    ]

    if args.bf16:
        cmd.append("--bf16")
    cmd.extend(["--report_to", "wandb" if args.wandb else "none"])

    return run_command(cmd, "PRM Training")


def train_editor(args):
    """Train the Diffusion Editor."""
    cmd = [
        sys.executable, "-m", "src.training.train_editor",
        "--base_model", args.editor_base_model,
        "--output_dir", str(args.output_dir / "editor"),
        "--learning_rate", str(args.learning_rate),
        "--num_train_epochs", str(args.epochs),
        "--per_device_train_batch_size", str(args.batch_size),
        "--gradient_accumulation_steps", str(args.gradient_accumulation_steps),
        "--mask_ratio_min", str(args.mask_ratio_min),
        "--mask_ratio_max", str(args.mask_ratio_max),
    ]

    if args.bf16:
        cmd.append("--bf16")
    cmd.extend(["--report_to", "wandb" if args.wandb else "none"])

    return run_command(cmd, "Diffusion Editor Training")


def main():
    parser = argparse.ArgumentParser(description="Training script")
    parser.add_argument(
        "target",
        choices=["prm", "editor", "all"],
        help="What to train: prm, editor, or all"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=Path("./checkpoints"),
        help="Output directory for checkpoints"
    )
    parser.add_argument(
        "--prm-base-model",
        type=str,
        default="Qwen/Qwen2.5-Math-7B-Instruct",
        help="Base model for PRM"
    )
    parser.add_argument(
        "--prm-dataset",
        type=str,
        default="trl-lib/math_shepherd",
        help="Dataset for PRM training"
    )
    parser.add_argument(
        "--editor-base-model",
        type=str,
        default="GSAI-ML/LLaDA-8B-Instruct",
        help="Base model for Editor"
    )
    parser.add_argument(
        "--learning-rate", "-lr",
        type=float,
        default=2e-5,
        help="Learning rate"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size", "-bs",
        type=int,
        default=4,
        help="Batch size"
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=4,
        help="Gradient accumulation steps"
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.1,
        help="Warmup ratio for schedulers"
    )
    parser.add_argument(
        "--mask-ratio-min",
        type=float,
        default=0.3,
        help="Minimum mask ratio for editor training"
    )
    parser.add_argument(
        "--mask-ratio-max",
        type=float,
        default=0.7,
        help="Maximum mask ratio for editor training"
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        default=True,
        help="Use bfloat16 (default)"
    )
    parser.add_argument(
        "--no-bf16",
        action="store_false",
        dest="bf16",
        help="Disable bfloat16"
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable Weights & Biases logging"
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="hybrid-ar-diffusion",
        help="W&B project name"
    )

    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    if args.target in ["prm", "all"]:
        results["prm"] = train_prm(args)

    if args.target in ["editor", "all"]:
        results["editor"] = train_editor(args)

    print("\n" + "="*50)
    print("Training Complete!")
    print("="*50)
    for target, success in results.items():
        status = "SUCCESS" if success else "FAILED"
        print(f"  {target}: {status}")


if __name__ == "__main__":
    main()
