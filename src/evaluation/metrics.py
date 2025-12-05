"""
Evaluation Metrics - Pass@k, RSR, Regression Rate, etc.
"""
from typing import List, Dict, Optional
from dataclasses import dataclass, field
import numpy as np
from collections import defaultdict


def compute_pass_at_k(
    n: int,
    c: int,
    k: int,
) -> float:
    """
    Calculate pass@k metric.

    Args:
        n: Total number of samples
        c: Number of correct samples
        k: k value for pass@k

    Returns:
        pass@k probability
    """
    if n - c < k:
        return 1.0

    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))


def compute_pass_at_k_batch(
    results: List[Dict],
    k_values: List[int] = [1, 5, 10],
) -> Dict[str, float]:
    """
    Compute pass@k for multiple k values.

    For proper pass@k calculation, results should be grouped by problem_id.
    Each problem should have multiple samples (n samples per problem).

    Args:
        results: List of result dicts with 'passed' and optionally 'problem_id' fields.
                 If 'problem_id' is present, groups samples by problem.
                 Otherwise, treats each result as a separate problem with 1 sample (pass@1 = accuracy).

    Returns:
        Dict mapping k to pass@k value
    """
    # Check if results are grouped by problem_id
    if results and "problem_id" in results[0]:
        # Group results by problem_id
        from collections import defaultdict
        problems = defaultdict(list)
        for r in results:
            problems[r["problem_id"]].append(r.get("passed", False))

        # Compute pass@k for each problem and average
        pass_at_k_results: Dict[str, float] = {}
        for k in k_values:
            problem_scores = []
            for problem_id, passed_list in problems.items():
                n = len(passed_list)
                c = sum(passed_list)
                if k <= n:
                    problem_scores.append(compute_pass_at_k(n, c, k))
            if problem_scores:
                pass_at_k_results[f"pass@{k}"] = np.mean(problem_scores)

        return pass_at_k_results
    else:
        # Fallback: treat each result as a separate problem (only pass@1 is meaningful)
        n_problems = len(results)
        n_passed = sum(1 for r in results if r.get("passed", False))

        if n_problems == 0:
            return {}

        return {f"pass@1": n_passed / n_problems}


def compute_repair_success_rate(
    results: List[Dict],
) -> float:
    """
    Compute Repair Success Rate (RSR).

    RSR = (problems fixed by refinement) / (problems that initially failed)

    Args:
        results: List of result dicts with 'passed' and 'refinement_count'

    Returns:
        RSR value between 0 and 1
    """
    # Problems that initially failed (needed refinement)
    initially_failed = [
        r for r in results
        if r.get("refinement_count", 0) > 0 or not r.get("initial_passed", r.get("passed"))
    ]

    if not initially_failed:
        return 0.0

    # Of those, how many passed after refinement
    fixed = sum(1 for r in initially_failed if r.get("passed", False))

    return fixed / len(initially_failed)


def compute_regression_rate(
    results: List[Dict],
) -> float:
    """
    Compute Regression Rate.

    RR = (problems broken by refinement) / (problems that initially passed)

    Args:
        results: List of result dicts

    Returns:
        Regression rate between 0 and 1
    """
    # Problems that initially passed
    initially_passed = [
        r for r in results
        if r.get("initial_passed", False)
    ]

    if not initially_passed:
        return 0.0

    # Of those, how many failed after refinement
    broken = sum(1 for r in initially_passed if not r.get("passed", True))

    return broken / len(initially_passed)


def compute_average_refinements(
    results: List[Dict],
) -> float:
    """
    Compute average number of refinement iterations.

    Args:
        results: List of result dicts with 'refinement_count'

    Returns:
        Average refinement count
    """
    counts = [r.get("refinement_count", 0) for r in results]
    return np.mean(counts) if counts else 0.0


def compute_compute_overhead(
    results: List[Dict],
    baseline_time: float = 1.0,
) -> float:
    """
    Compute relative compute overhead vs baseline.

    Args:
        results: List of result dicts
        baseline_time: Baseline time per problem (normalized to 1.0)

    Returns:
        Compute overhead multiplier
    """
    # Estimate overhead based on refinement counts
    # Each refinement adds roughly 1x overhead (PRM + editor)
    refinements = [r.get("refinement_count", 0) for r in results]
    avg_refinements = np.mean(refinements) if refinements else 0

    # Base generation = 1x, each refinement = ~1x additional
    return 1.0 + avg_refinements


@dataclass
class EvaluationMetrics:
    """Container for all evaluation metrics."""

    # Pass rates
    pass_at_1: Optional[float] = None
    pass_at_5: Optional[float] = None
    pass_at_10: Optional[float] = None

    # Refinement metrics
    repair_success_rate: float = 0.0
    regression_rate: float = 0.0
    avg_refinements: float = 0.0

    # Efficiency
    compute_overhead: float = 1.0

    # Breakdown by difficulty/type
    breakdown: Dict = field(default_factory=dict)

    @classmethod
    def from_results(
        cls,
        results: List[Dict],
        k_values: List[int] = [1, 5, 10],
    ) -> "EvaluationMetrics":
        """Compute all metrics from results."""
        pass_at_k = compute_pass_at_k_batch(results, k_values)

        return cls(
            pass_at_1=pass_at_k.get("pass@1"),
            pass_at_5=pass_at_k.get("pass@5"),
            pass_at_10=pass_at_k.get("pass@10"),
            repair_success_rate=compute_repair_success_rate(results),
            regression_rate=compute_regression_rate(results),
            avg_refinements=compute_average_refinements(results),
            compute_overhead=compute_compute_overhead(results),
        )

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "pass@1": self.pass_at_1,
            "pass@5": self.pass_at_5,
            "pass@10": self.pass_at_10,
            "repair_success_rate": self.repair_success_rate,
            "regression_rate": self.regression_rate,
            "avg_refinements": self.avg_refinements,
            "compute_overhead": self.compute_overhead,
            "breakdown": self.breakdown,
        }

    def print_summary(self, title: str = "Results"):
        """Print formatted summary."""
        def fmt(value: Optional[float]) -> str:
            return f"{value:.3f}" if value is not None else "n/a"

        print(f"\n{'=' * 50}")
        print(f"=== {title} ===")
        print(f"{'=' * 50}")
        print(f"Pass@1:              {fmt(self.pass_at_1)}")
        print(f"Pass@5:              {fmt(self.pass_at_5)}")
        print(f"Pass@10:             {fmt(self.pass_at_10)}")
        print(f"Repair Success Rate: {self.repair_success_rate:.3f}")
        print(f"Regression Rate:     {self.regression_rate:.3f}")
        print(f"Avg Refinements:     {self.avg_refinements:.2f}")
        print(f"Compute Overhead:    {self.compute_overhead:.2f}x")

        if self.breakdown:
            print(f"\n--- Breakdown ---")
            for key, value in self.breakdown.items():
                print(f"  {key}: {value:.3f}")


def compare_metrics(
    baseline: EvaluationMetrics,
    hybrid: EvaluationMetrics,
    title: str = "Comparison",
):
    """Print comparison between baseline and hybrid."""
    def fmt(value: Optional[float]) -> str:
        return f"{value:.3f}" if value is not None else "n/a"

    print(f"\n{'=' * 60}")
    print(f"=== {title} ===")
    print(f"{'=' * 60}")
    print(f"{'Metric':<25} {'Baseline':<12} {'Hybrid':<12} {'Delta':<12}")
    print("-" * 60)

    metrics = [
        ("Pass@1", baseline.pass_at_1, hybrid.pass_at_1),
        ("Pass@5", baseline.pass_at_5, hybrid.pass_at_5),
        ("Pass@10", baseline.pass_at_10, hybrid.pass_at_10),
        ("Repair Success Rate", baseline.repair_success_rate, hybrid.repair_success_rate),
        ("Regression Rate", baseline.regression_rate, hybrid.regression_rate),
        ("Avg Refinements", baseline.avg_refinements, hybrid.avg_refinements),
        ("Compute Overhead", baseline.compute_overhead, hybrid.compute_overhead),
    ]

    for name, base_val, hybrid_val in metrics:
        if base_val is None or hybrid_val is None:
            delta_str = "n/a"
        else:
            delta = hybrid_val - base_val
            delta_str = f"+{delta:.3f}" if delta > 0 else f"{delta:.3f}"
        print(f"{name:<25} {fmt(base_val):<12} {fmt(hybrid_val):<12} {delta_str:<12}")
