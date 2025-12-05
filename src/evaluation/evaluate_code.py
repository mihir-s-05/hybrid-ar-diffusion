"""
Evaluate Code - HumanEval and MBPP evaluation
"""
import os
import json
import argparse
from typing import Dict, List, Optional
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.hybrid_pipeline import HybridPipeline, PipelineConfig
from data.dataset_loaders import load_dataset
from .metrics import EvaluationMetrics, compare_metrics


def evaluate_humaneval(
    pipeline: HybridPipeline,
    output_dir: str = "./results/humaneval",
    verbose: bool = True,
) -> EvaluationMetrics:
    """
    Evaluate on HumanEval dataset.

    Args:
        pipeline: Hybrid pipeline instance
        output_dir: Directory to save results
        verbose: Print progress

    Returns:
        EvaluationMetrics
    """
    print("Loading HumanEval dataset...")
    dataset = load_dataset("humaneval")

    results = []
    os.makedirs(output_dir, exist_ok=True)

    problems = list(dataset)
    iterator = tqdm(problems, desc="Evaluating HumanEval") if verbose else problems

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
        metrics.print_summary("HumanEval Results")

    return metrics


def evaluate_mbpp(
    pipeline: HybridPipeline,
    output_dir: str = "./results/mbpp",
    verbose: bool = True,
) -> EvaluationMetrics:
    """
    Evaluate on MBPP dataset.

    Args:
        pipeline: Hybrid pipeline instance
        output_dir: Directory to save results
        verbose: Print progress

    Returns:
        EvaluationMetrics
    """
    print("Loading MBPP dataset...")
    dataset = load_dataset("mbpp")

    results = []
    os.makedirs(output_dir, exist_ok=True)

    problems = list(dataset)
    iterator = tqdm(problems, desc="Evaluating MBPP") if verbose else problems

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
        metrics.print_summary("MBPP Results")

    return metrics


def evaluate_baseline(
    ar_model: str,
    task: str = "humaneval",
    output_dir: str = "./results/baseline",
    verbose: bool = True,
) -> EvaluationMetrics:
    """
    Evaluate baseline (AR only, no refinement).

    Args:
        ar_model: AR model to use
        task: Task to evaluate (humaneval or mbpp)
        output_dir: Directory to save results
        verbose: Print progress

    Returns:
        EvaluationMetrics
    """
    from models.ar_generator import ARGenerator
    from verifiers.code_verifier import HumanEvalVerifier, MBPPVerifier

    print(f"Loading AR generator: {ar_model}")
    ar_generator = ARGenerator(model_name=ar_model)

    if task == "humaneval":
        dataset = load_dataset("humaneval")
        verifier = HumanEvalVerifier()
    else:
        dataset = load_dataset("mbpp")
        verifier = MBPPVerifier()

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
            task_type="code",
        )

        # Verify
        if task == "humaneval":
            verification = verifier.verify_humaneval(draft["answer"], problem)
        else:
            verification = verifier.verify_mbpp(draft["answer"], problem)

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
    parser = argparse.ArgumentParser(description="Evaluate Code Generation")
    parser.add_argument("--task", type=str, default="humaneval",
                       choices=["humaneval", "mbpp"])
    parser.add_argument("--ar_model", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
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
        baseline_metrics = evaluate_baseline(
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
            task_type="code",
        )

        print("Initializing hybrid pipeline...")
        pipeline = HybridPipeline(config)

        if args.task == "humaneval":
            hybrid_metrics = evaluate_humaneval(
                pipeline=pipeline,
                output_dir=os.path.join(output_dir, "hybrid"),
                verbose=args.verbose,
            )
        else:
            hybrid_metrics = evaluate_mbpp(
                pipeline=pipeline,
                output_dir=os.path.join(output_dir, "hybrid"),
                verbose=args.verbose,
            )

        # Also run baseline for comparison
        print("\nRunning baseline for comparison...")
        baseline_metrics = evaluate_baseline(
            ar_model=args.ar_model,
            task=args.task,
            output_dir=os.path.join(output_dir, "baseline"),
            verbose=args.verbose,
        )

        # Compare
        compare_metrics(baseline_metrics, hybrid_metrics, f"{args.task} Comparison")


if __name__ == "__main__":
    main()
