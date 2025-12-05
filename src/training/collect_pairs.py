"""
Collect Training Pairs - Generate wrong->right pairs for editor training
"""
import os
import argparse
from typing import Optional

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.ar_generator import ARGenerator
from verifiers.code_verifier import HumanEvalVerifier
from verifiers.math_verifier import MathVerifier
from data.dataset_loaders import load_dataset
from data.wrong_right_collector import WrongRightCollector


def collect_training_pairs(
    ar_model: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
    dataset_name: str = "humaneval",
    output_dir: str = "./data/wrong_right_pairs",
    num_samples_per_problem: int = 16,
    temperature: float = 0.7,
    max_problems: Optional[int] = None,
    task_type: str = "code",
    verbose: bool = True,
):
    """
    Collect wrong->right training pairs.

    Args:
        ar_model: AR model to use for generation
        dataset_name: Dataset to use (humaneval, mbpp, gsm8k, math)
        output_dir: Directory to save pairs
        num_samples_per_problem: Number of samples per problem
        temperature: Sampling temperature
        max_problems: Maximum number of problems to process
        task_type: "code" or "math"
        verbose: Print progress
    """
    print(f"Loading AR generator: {ar_model}")
    ar_generator = ARGenerator(model_name=ar_model)

    print(f"Loading verifier for {task_type}")
    if task_type == "code":
        verifier = HumanEvalVerifier()
    else:
        verifier = MathVerifier()

    print(f"Loading dataset: {dataset_name}")
    dataset = load_dataset(dataset_name)

    print(f"Creating collector (output: {output_dir})")
    collector = WrongRightCollector(
        ar_generator=ar_generator,
        verifier=verifier,
        output_dir=output_dir,
        samples_per_problem=num_samples_per_problem,
        temperature=temperature,
    )

    print("Collecting pairs...")
    pairs = collector.collect_from_dataset(
        dataset=dataset,
        task_type=task_type,
        max_problems=max_problems,
        verbose=verbose,
    )

    print(f"\nCollection complete!")
    print(f"Total pairs collected: {len(pairs)}")
    print(f"Saved to: {output_dir}")

    # Print statistics
    if pairs:
        error_types = {}
        for pair in pairs:
            et = pair.error_type or "unknown"
            error_types[et] = error_types.get(et, 0) + 1

        print("\nError type distribution:")
        for et, count in sorted(error_types.items(), key=lambda x: -x[1]):
            print(f"  {et}: {count} ({100*count/len(pairs):.1f}%)")

    return pairs


def main():
    parser = argparse.ArgumentParser(description="Collect Wrong->Right Training Pairs")
    parser.add_argument("--ar_model", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--dataset", type=str, default="humaneval",
                       choices=["humaneval", "mbpp", "gsm8k", "math"])
    parser.add_argument("--output_dir", type=str, default="./data/wrong_right_pairs")
    parser.add_argument("--num_samples_per_problem", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_problems", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--verbose", action="store_true", default=True)

    args = parser.parse_args()

    # Determine task type
    task_type = "math" if args.dataset in ["gsm8k", "math"] else "code"

    collect_training_pairs(
        ar_model=args.ar_model,
        dataset_name=args.dataset,
        output_dir=args.output_dir,
        num_samples_per_problem=args.num_samples_per_problem,
        temperature=args.temperature,
        max_problems=args.max_problems,
        task_type=task_type,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
