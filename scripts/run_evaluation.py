#!/usr/bin/env python
"""
Cross-platform script to run full evaluation on all benchmarks.

Usage:
    python scripts/run_evaluation.py
    python scripts/run_evaluation.py --output-dir ./results/my_eval
    python scripts/run_evaluation.py --tasks humaneval gsm8k
"""
import argparse
import subprocess
import sys
import os
from pathlib import Path


def run_command(cmd: list, description: str) -> bool:
    """Run a command and return success status."""
    print(f"\n{'='*50}")
    print(f"Running: {description}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*50}\n")

    result = subprocess.run(cmd, cwd=Path(__file__).parent.parent)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="Run evaluation suite")
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="./results/full_eval",
        help="Output directory for results"
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["humaneval", "mbpp", "gsm8k", "math"],
        choices=["humaneval", "mbpp", "gsm8k", "math"],
        help="Tasks to evaluate"
    )
    parser.add_argument(
        "--max-refinements",
        type=int,
        default=3,
        help="Maximum refinement iterations"
    )
    parser.add_argument(
        "--ar-model",
        type=str,
        default=None,
        help="AR model override (task-specific defaults used if not set)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output"
    )

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("="*60)
    print("Running Full Evaluation Suite")
    print(f"Output: {output_dir}")
    print(f"Tasks: {', '.join(args.tasks)}")
    print("="*60)

    results = {}

    # Define task configurations
    task_configs = {
        "humaneval": {
            "type": "code",
            "ar_model": args.ar_model or "Qwen/Qwen2.5-Coder-7B-Instruct",
            "module": "src.evaluation.evaluate_code",
        },
        "mbpp": {
            "type": "code",
            "ar_model": args.ar_model or "Qwen/Qwen2.5-Coder-7B-Instruct",
            "module": "src.evaluation.evaluate_code",
        },
        "gsm8k": {
            "type": "math",
            "ar_model": args.ar_model or "Qwen/Qwen2.5-Math-7B-Instruct",
            "module": "src.evaluation.evaluate_math",
        },
        "math": {
            "type": "math",
            "ar_model": args.ar_model or "Qwen/Qwen2.5-Math-7B-Instruct",
            "module": "src.evaluation.evaluate_math",
        },
    }

    # Run each task
    for task in args.tasks:
        config = task_configs[task]
        task_output = output_dir / task

        cmd = [
            sys.executable, "-m", config["module"],
            "--task", task,
            "--ar_model", config["ar_model"],
            "--prm_model", "Qwen/Qwen2.5-Math-7B-PRM800K",
            "--editor_model", "GSAI-ML/LLaDA-8B-Instruct",
            "--max_refinements", str(args.max_refinements),
            "--output_dir", str(task_output),
        ]

        if args.verbose:
            cmd.append("--verbose")

        success = run_command(cmd, f"{task.upper()} Evaluation")
        results[task] = "PASSED" if success else "FAILED"

    # Print summary
    print("\n" + "="*60)
    print("Evaluation Complete!")
    print("="*60)
    for task, status in results.items():
        print(f"  {task}: {status}")
    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
