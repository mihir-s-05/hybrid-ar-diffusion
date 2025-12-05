#!/usr/bin/env python
"""
Demo Script - Quick demonstration of the hybrid AR-diffusion pipeline

This script provides a simple demonstration of the pipeline components.
It can run in two modes:
1. Simulation mode (default): No GPU required, uses mocked components
2. Full mode: Requires GPU and downloaded models

Usage:
    python scripts/demo.py                  # Simulation mode
    python scripts/demo.py --full           # Full mode with real models
    python scripts/demo.py --problem CODE   # Custom problem (simulation)
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def run_simulation():
    """Run pipeline simulation without GPU."""
    print("="*60)
    print("Hybrid AR-Diffusion Pipeline - Simulation Demo")
    print("="*60)
    print()

    from verifiers.code_verifier import CodeVerifier, HumanEvalVerifier
    from verifiers.math_verifier import MathVerifier
    from models.controller import DecisionController, RefinementAction
    from evaluation.metrics import EvaluationMetrics

    # === Code Generation Demo ===
    print("### Code Generation Demo ###")
    print()

    problem = {
        "task_id": "demo/add",
        "prompt": '''def add(a: int, b: int) -> int:
    """Add two numbers and return the result."""
''',
        "test": '''
def check(candidate):
    assert candidate(1, 2) == 3
    assert candidate(-5, 5) == 0
    assert candidate(100, 200) == 300
''',
        "entry_point": "add",
    }

    # Simulate AR draft (buggy)
    buggy_code = "    return a - b  # Oops, wrong operator!"

    # Simulate AR draft (correct)
    correct_code = "    return a + b"

    print(f"Problem: {problem['task_id']}")
    print(f"Prompt:\n{problem['prompt']}")

    # Step 1: Generate (simulated)
    print("Step 1: AR Generator produces draft")
    print(f"  Draft: {buggy_code}")
    print()

    # Step 2: Verify
    print("Step 2: Verifier checks the code")
    verifier = HumanEvalVerifier()
    result = verifier.verify_humaneval(buggy_code, problem)
    print(f"  Passed: {result.passed}")
    if not result.passed:
        print(f"  Error: Tests failed")
    print()

    # Step 3: PRM scores (simulated)
    print("Step 3: PRM scores blocks")
    block_scores = [(0, 0.3)]  # Low confidence on the buggy line
    print(f"  Block 0 score: {block_scores[0][1]} (low confidence)")
    print()

    # Step 4: Controller decision
    print("Step 4: Controller decides action")
    controller = DecisionController(max_refinements=3, prm_threshold=0.5)
    decision = controller.decide(
        verification_passed=result.passed,
        block_scores=block_scores,
        current_score=0.3,
    )
    print(f"  Action: {decision.action.value}")
    print(f"  Target: Block {decision.target_blocks}")
    print()

    # Step 5: Diffusion refinement (simulated)
    print("Step 5: Diffusion Editor refines block")
    print(f"  Original: {buggy_code}")
    print(f"  Refined:  {correct_code}")
    print()

    # Step 6: Re-verify
    print("Step 6: Re-verify refined code")
    result_fixed = verifier.verify_humaneval(correct_code, problem)
    print(f"  Passed: {result_fixed.passed}")
    print()

    # === Math Demo ===
    print("### Math Verification Demo ###")
    print()

    math_verifier = MathVerifier()

    test_cases = [
        ("42", "42", "Exact match"),
        ("The answer is 72", "72", "Extract from text"),
        ("\\boxed{15}", "15", "LaTeX boxed"),
        ("1/2", "0.5", "Fraction to decimal"),
    ]

    for answer, expected, desc in test_cases:
        result = math_verifier.verify(answer, expected)
        status = "PASS" if result.passed else "FAIL"
        print(f"  [{status}] {desc}: '{answer}' == '{expected}'")

    print()

    # === Metrics Demo ===
    print("### Evaluation Metrics Demo ###")
    print()

    # Simulated batch results
    results = [
        {"passed": True, "refinement_count": 0},   # Passed first try
        {"passed": True, "refinement_count": 0},   # Passed first try
        {"passed": True, "refinement_count": 1},   # Passed after 1 refinement
        {"passed": True, "refinement_count": 2},   # Passed after 2 refinements
        {"passed": False, "refinement_count": 3},  # Failed after max refinements
    ]

    metrics = EvaluationMetrics.from_results(results)

    print(f"  Pass@1:           {metrics.pass_at_1:.1%}")
    print(f"  Avg Refinements:  {metrics.avg_refinements:.2f}")
    print(f"  RSR:              {metrics.repair_success_rate:.1%}")
    print()

    print("="*60)
    print("Simulation complete!")
    print("="*60)


def run_full_demo(device="cuda"):
    """Run full demo with real models."""
    print("="*60)
    print("Hybrid AR-Diffusion Pipeline - Full Demo (GPU)")
    print("="*60)
    print()

    from inference.hybrid_pipeline import HybridPipeline, PipelineConfig

    config = PipelineConfig(
        ar_model="Qwen/Qwen2.5-Coder-7B-Instruct",
        prm_model="Qwen/Qwen2.5-Math-7B-PRM800K",
        editor_model="GSAI-ML/LLaDA-8B-Instruct",
        max_refinements=3,
        task_type="code",
        device=device,
    )

    print("Loading pipeline...")
    pipeline = HybridPipeline(config)

    problem = {
        "task_id": "demo/fibonacci",
        "prompt": '''def fibonacci(n: int) -> int:
    """Return the n-th Fibonacci number.
    >>> fibonacci(0)
    0
    >>> fibonacci(1)
    1
    >>> fibonacci(10)
    55
    """
''',
        "test": '''
def check(candidate):
    assert candidate(0) == 0
    assert candidate(1) == 1
    assert candidate(2) == 1
    assert candidate(5) == 5
    assert candidate(10) == 55
''',
        "entry_point": "fibonacci",
    }

    print(f"\nSolving: {problem['task_id']}")
    print("-"*40)

    result = pipeline.generate(problem, verbose=True)

    print("\n" + "="*40)
    print(f"Result: {'PASSED' if result['passed'] else 'FAILED'}")
    print(f"Refinements: {result['refinement_count']}")
    print("\nGenerated code:")
    print(result['answer'])
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description="Demo Script")
    parser.add_argument("--full", action="store_true",
                       help="Run full demo with GPU")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device for full mode")

    args = parser.parse_args()

    if args.full:
        run_full_demo(args.device)
    else:
        run_simulation()


if __name__ == "__main__":
    main()
