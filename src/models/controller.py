"""
Decision Controller - Orchestrates when and how to apply refinement
"""
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum


class RefinementAction(Enum):
    """Possible refinement actions."""

    ACCEPT = "accept"  # Solution is good, accept it
    REFINE = "refine"  # Refine specific blocks
    REGENERATE = "regenerate"  # Regenerate from scratch
    ABORT = "abort"  # Give up (budget exhausted)


@dataclass
class ControllerDecision:
    """Decision made by the controller."""

    action: RefinementAction
    target_blocks: Optional[List[int]] = None
    confidence: float = 0.0
    reason: str = ""


class DecisionController:
    """
    Decision controller for the hybrid pipeline.

    Determines when to refine, which blocks to target, and when to stop.

    Budget system:
    - max_refinements: Maximum REFINE actions (targeted block edits)
    - max_regenerations: Maximum REGENERATE actions (full regeneration)
    - These are separate limits, not shared
    """

    def __init__(
        self,
        max_refinements: int = 3,
        max_regenerations: int = 2,
        prm_threshold: float = 0.5,
        min_improvement: float = 0.05,
        blocks_per_iteration: int = 2,
    ):
        self.max_refinements = max_refinements
        self.max_regenerations = max_regenerations
        self.prm_threshold = prm_threshold
        self.min_improvement = min_improvement
        self.blocks_per_iteration = blocks_per_iteration

        # Track history for making decisions
        self.refinement_count = 0
        self.regeneration_count = 0
        self.score_history: List[float] = []
        self.verification_history: List[bool] = []

    def reset(self):
        """Reset controller state for a new problem."""
        self.refinement_count = 0
        self.regeneration_count = 0
        self.score_history = []
        self.verification_history = []

    def decide(
        self,
        verification_passed: bool,
        block_scores: List[Tuple[int, float]],
        current_score: float,
    ) -> ControllerDecision:
        """
        Decide what action to take based on current state.

        Args:
            verification_passed: Whether the solution passed verification
            block_scores: List of (block_idx, score) tuples from PRM
            current_score: Overall solution score

        Returns:
            ControllerDecision with action and target blocks
        """
        # Record history
        self.verification_history.append(verification_passed)
        self.score_history.append(current_score)

        # If verification passed, accept
        if verification_passed:
            return ControllerDecision(
                action=RefinementAction.ACCEPT,
                confidence=current_score,
                reason="Verification passed",
            )

        # Check if both budgets are exhausted
        refinements_exhausted = self.refinement_count >= self.max_refinements
        regenerations_exhausted = self.regeneration_count >= self.max_regenerations

        if refinements_exhausted and regenerations_exhausted:
            return ControllerDecision(
                action=RefinementAction.ABORT,
                confidence=current_score,
                reason=f"Budget exhausted (refinements: {self.refinement_count}/{self.max_refinements}, "
                       f"regenerations: {self.regeneration_count}/{self.max_regenerations})",
            )

        # Check if making progress - if not, try regeneration
        if not self._is_making_progress():
            if not regenerations_exhausted:
                self.regeneration_count += 1
                return ControllerDecision(
                    action=RefinementAction.REGENERATE,
                    confidence=current_score,
                    reason=f"Not making progress, regenerating (attempt {self.regeneration_count}/{self.max_regenerations})",
                )
            elif refinements_exhausted:
                return ControllerDecision(
                    action=RefinementAction.ABORT,
                    confidence=current_score,
                    reason="Not making progress and all budgets exhausted",
                )

        # Find blocks to refine
        target_blocks = self._select_target_blocks(block_scores)

        if not target_blocks:
            # No low-confidence blocks found, try regeneration
            if not regenerations_exhausted:
                self.regeneration_count += 1
                return ControllerDecision(
                    action=RefinementAction.REGENERATE,
                    confidence=current_score,
                    reason=f"No low-confidence blocks, regenerating (attempt {self.regeneration_count}/{self.max_regenerations})",
                )
            else:
                return ControllerDecision(
                    action=RefinementAction.ABORT,
                    confidence=current_score,
                    reason="No blocks to refine and regeneration budget exhausted",
                )

        # Check refinement budget before refining
        if refinements_exhausted:
            # Can't refine, try regeneration if available
            if not regenerations_exhausted:
                self.regeneration_count += 1
                return ControllerDecision(
                    action=RefinementAction.REGENERATE,
                    confidence=current_score,
                    reason=f"Refinement budget exhausted, regenerating (attempt {self.regeneration_count}/{self.max_regenerations})",
                )
            else:
                return ControllerDecision(
                    action=RefinementAction.ABORT,
                    confidence=current_score,
                    reason="All budgets exhausted",
                )

        self.refinement_count += 1

        return ControllerDecision(
            action=RefinementAction.REFINE,
            target_blocks=target_blocks,
            confidence=current_score,
            reason=f"Refining blocks {target_blocks} (refinement {self.refinement_count}/{self.max_refinements})",
        )

    def _is_making_progress(self) -> bool:
        """Check if refinement is improving the solution."""
        if len(self.score_history) < 2:
            return True

        # Check if score is improving
        recent_improvement = self.score_history[-1] - self.score_history[-2]

        # Also check for oscillation (same blocks being refined repeatedly)
        if len(self.score_history) >= 3:
            # If last 3 scores are similar, we might be stuck
            recent_scores = self.score_history[-3:]
            score_variance = max(recent_scores) - min(recent_scores)
            if score_variance < self.min_improvement:
                return False

        return recent_improvement > -self.min_improvement

    def _select_target_blocks(
        self, block_scores: List[Tuple[int, float]]
    ) -> List[int]:
        """Select which blocks to refine."""
        # Filter blocks below threshold
        low_conf_blocks = [
            (idx, score)
            for idx, score in block_scores
            if score < self.prm_threshold
        ]

        if not low_conf_blocks:
            return []

        # Sort by score (ascending) and take k lowest
        low_conf_blocks.sort(key=lambda x: x[1])
        target_blocks = [
            idx for idx, _ in low_conf_blocks[: self.blocks_per_iteration]
        ]

        return target_blocks

    def should_use_best_of_n(
        self, n_samples: int, verification_results: List[bool]
    ) -> bool:
        """
        Decide if we should just use best-of-n instead of refinement.

        If most samples pass, refinement might not be needed.
        """
        pass_rate = sum(verification_results) / n_samples if n_samples > 0 else 0
        return pass_rate > 0.5  # If >50% pass, best-of-n is probably fine

    def get_stats(self) -> Dict:
        """Get controller statistics."""
        return {
            "refinement_count": self.refinement_count,
            "regeneration_count": self.regeneration_count,
            "total_attempts": self.refinement_count + self.regeneration_count,
            "score_history": self.score_history,
            "verification_history": self.verification_history,
            "final_passed": self.verification_history[-1]
            if self.verification_history
            else None,
        }


class AdaptiveController(DecisionController):
    """
    Adaptive controller that adjusts parameters based on performance.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.problem_history: List[Dict] = []

    def update_from_history(self):
        """Update parameters based on historical performance."""
        if len(self.problem_history) < 10:
            return  # Need enough data

        # Calculate success rate at different refinement counts
        success_by_count = {}
        for record in self.problem_history:
            count = record.get("refinement_count", 0)
            passed = record.get("passed", False)

            if count not in success_by_count:
                success_by_count[count] = {"total": 0, "passed": 0}

            success_by_count[count]["total"] += 1
            if passed:
                success_by_count[count]["passed"] += 1

        # Adjust max_refinements based on marginal improvement
        for count in sorted(success_by_count.keys()):
            if count == 0:
                continue

            prev_rate = success_by_count.get(count - 1, {}).get("passed", 0) / max(
                success_by_count.get(count - 1, {}).get("total", 1), 1
            )
            curr_rate = success_by_count[count]["passed"] / max(
                success_by_count[count]["total"], 1
            )

            if curr_rate - prev_rate < 0.02:  # Less than 2% improvement
                self.max_refinements = count
                break

    def record_result(
        self, passed: bool, refinement_count: int, problem_id: str = None
    ):
        """Record result for adaptive learning."""
        self.problem_history.append(
            {
                "problem_id": problem_id,
                "passed": passed,
                "refinement_count": refinement_count,
            }
        )

        # Periodically update parameters
        if len(self.problem_history) % 50 == 0:
            self.update_from_history()
