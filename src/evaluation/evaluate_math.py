"""
Evaluate Math - GSM8K and MATH evaluation
"""
import os
import json
import argparse
from typing import Dict, List
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.hybrid_pipeline import HybridPipeline, PipelineConfig
from data.dataset_loaders import load_dataset
from .metrics import EvaluationMetrics, compare_metrics


def evaluate_gsm8k(
    pipeline: HybridPipeline,
    output_dir: str = "./results/gsm8k",
    verbose: bool = True,
) -> EvaluationMetrics:
    """
    Evaluate on GSM8K dataset.

    Args:
        pipeline: Hybrid pipeline instance
        output_dir: Directory to save results
        verbose: Print progress

    Returns:
        EvaluationMetrics
    """
    print("Loading GSM8K dataset...")
    dataset = load_dataset("gsm8k")

    results = []
    os.makedirs(output_dir, exist_ok=True)

    problems = list(dataset)
    iterator = tqdm(problems, desc="Evaluating GSM8K") if verbose else problems

    for problem in iterator:
        result = pipeline.generate(problem, verbose=False)
        results.append(result)

        # Save incrementally
        with open(os.path.join(output_dir, "results.jsonl"), "a") as f:
            f.write(json.dumps(result, default=str) + "\n")

    # Compute metrics
    metrics = EvaluationMetrics.from_results(results)

    # Save metrics
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics.to_dict(), f, indent=2)

    if verbose:
        metrics.print_summary("GSM8K Results")

    return metrics


def evaluate_math(
    pipeline: HybridPipeline,
    output_dir: str = "./results/math",
    verbose: bool = True,
) -> EvaluationMetrics:
    """
    Evaluate on MATH (competition math) dataset.

    Args:
        pipeline: Hybrid pipeline instance
        output_dir: Directory to save results
        verbose: Print progress

    Returns:
        EvaluationMetrics
    """
    print("Loading MATH dataset...")
    dataset = load_dataset("math")

    results = []
    os.makedirs(output_dir, exist_ok=True)

    problems = list(dataset)
    iterator = tqdm(problems, desc="Evaluating MATH") if verbose else problems

    # Track by difficulty level
    by_level = {}

    for problem in iterator:
        result = pipeline.generate(problem, verbose=False)
        result["level"] = problem.get("level", "unknown")
        results.append(result)

        # Track by level
        level = result["level"]
        if level not in by_level:
            by_level[level] = []
        by_level[level].append(result)

        # Save incrementally
        with open(os.path.join(output_dir, "results.jsonl"), "a") as f:
            f.write(json.dumps(result, default=str) + "\n")

    # Compute metrics
    metrics = EvaluationMetrics.from_results(results)

    # Add breakdown by level
    for level, level_results in by_level.items():
        level_metrics = EvaluationMetrics.from_results(level_results)
        metrics.breakdown[f"level_{level}_pass@1"] = level_metrics.pass_at_1

    # Save metrics
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics.to_dict(), f, indent=2)

    if verbose:
        metrics.print_summary("MATH Results")

    return metrics


def evaluate_baseline_math(
    ar_model: str,
    task: str = "gsm8k",
    output_dir: str = "./results/baseline",
    verbose: bool = True,
) -> EvaluationMetrics:
    """
    Evaluate baseline (AR only) on math tasks.

    Args:
        ar_model: AR model to use
        task: Task to evaluate (gsm8k or math)
        output_dir: Directory to save results
        verbose: Print progress

    Returns:
        EvaluationMetrics
    """
    from models.ar_generator import ARGenerator
    from verifiers.math_verifier import GSM8KVerifier, MATHVerifier

    print(f"Loading AR generator: {ar_model}")
    ar_generator = ARGenerator(model_name=ar_model)

    if task == "gsm8k":
        dataset = load_dataset("gsm8k")
        verifier = GSM8KVerifier()
    else:
        dataset = load_dataset("math")
        verifier = MATHVerifier()

    results = []
    os.makedirs(output_dir, exist_ok=True)

    problems = list(dataset)
    iterator = tqdm(problems, desc=f"Baseline {task}") if verbose else problems

    for problem in iterator:
        prompt = problem.get("prompt", problem.get("question", ""))

        # Generate without refinement
        draft = ar_generator.generate(
            prompt=prompt,
            temperature=0.0,
            task_type="math",
        )

        # Verify
        if task == "gsm8k":
            verification = verifier.verify_gsm8k(draft["answer"], problem)
        else:
            verification = verifier.verify_math_dataset(draft["answer"], problem)

        result = {
            "prompt": prompt,
            "answer": draft["answer"],
            "passed": verification.passed,
            "refinement_count": 0,
        }
        results.append(result)

        # Save incrementally
        with open(os.path.join(output_dir, "results.jsonl"), "a") as f:
            f.write(json.dumps(result, default=str) + "\n")

    # Compute metrics
    metrics = EvaluationMetrics.from_results(results)

    # Save metrics
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics.to_dict(), f, indent=2)

    if verbose:
        metrics.print_summary(f"Baseline {task} Results")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate Math Reasoning")
    parser.add_argument("--task", type=str, default="gsm8k",
                       choices=["gsm8k", "math"])
    parser.add_argument("--ar_model", type=str, default="Qwen/Qwen2.5-Math-7B-Instruct")
    parser.add_argument("--prm_model", type=str, default="Qwen/Qwen2.5-Math-7B-PRM800K")
    parser.add_argument("--editor_model", type=str, default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--max_refinements", type=int, default=3)
    parser.add_argument("--output_dir", type=str, default="./results")
    parser.add_argument("--baseline_only", action="store_true")
    parser.add_argument("--verbose", action="store_true", default=True)

    args = parser.parse_args()

    output_dir = os.path.join(args.output_dir, args.task)

    if args.baseline_only:
        # Evaluate baseline only
        baseline_metrics = evaluate_baseline_math(
            ar_model=args.ar_model,
            task=args.task,
            output_dir=os.path.join(output_dir, "baseline"),
            verbose=args.verbose,
        )
    else:
        # Evaluate hybrid pipeline
        config = PipelineConfig(
            ar_model=args.ar_model,
            prm_model=args.prm_model,
            editor_model=args.editor_model,
            max_refinements=args.max_refinements,
            task_type="math",
        )

        print("Initializing hybrid pipeline...")
        pipeline = HybridPipeline(config)

        if args.task == "gsm8k":
            hybrid_metrics = evaluate_gsm8k(
                pipeline=pipeline,
                output_dir=os.path.join(output_dir, "hybrid"),
                verbose=args.verbose,
            )
        else:
            hybrid_metrics = evaluate_math(
                pipeline=pipeline,
                output_dir=os.path.join(output_dir, "hybrid"),
                verbose=args.verbose,
            )

        # Also run baseline for comparison
        print("\nRunning baseline for comparison...")
        baseline_metrics = evaluate_baseline_math(
            ar_model=args.ar_model,
            task=args.task,
            output_dir=os.path.join(output_dir, "baseline"),
            verbose=args.verbose,
        )

        # Compare
        compare_metrics(baseline_metrics, hybrid_metrics, f"{args.task} Comparison")


if __name__ == "__main__":
    main()
