"""
Refinement Loop - Iterative refinement logic
Handles the core loop of verify -> score -> refine -> re-verify
"""
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass
import time


@dataclass
class RefinementResult:
    """Result of a refinement iteration."""

    draft: Dict
    verification_passed: bool
    overall_score: float
    block_scores: List[tuple]
    refined_blocks: Optional[List[int]]
    iteration: int
    time_taken: float


class RefinementLoop:
    """
    Handles the iterative refinement process.

    Separates the refinement logic from the pipeline for modularity.
    """

    def __init__(
        self,
        prm,
        editor,
        verifier,
        verify_fn: Callable[[Dict, Dict], Any],
        max_iterations: int = 3,
        prm_threshold: float = 0.5,
        blocks_per_iteration: int = 2,
        denoising_steps: int = 8,
    ):
        self.prm = prm
        self.editor = editor
        self.verifier = verifier
        self.verify_fn = verify_fn
        self.max_iterations = max_iterations
        self.prm_threshold = prm_threshold
        self.blocks_per_iteration = blocks_per_iteration
        self.denoising_steps = denoising_steps

        # History tracking
        self.history: List[RefinementResult] = []

    def reset(self):
        """Reset the refinement loop state."""
        self.history = []

    def run(
        self,
        initial_draft: Dict,
        problem: Dict,
        verbose: bool = False,
    ) -> Dict:
        """
        Run the refinement loop.

        Args:
            initial_draft: Initial draft to refine
            problem: Problem dict for verification
            verbose: Print progress

        Returns:
            Final draft after refinement
        """
        self.reset()
        current_draft = initial_draft

        for iteration in range(self.max_iterations + 1):
            start_time = time.time()

            # Verify current draft
            verification = self.verify_fn(current_draft, problem)

            # Score with PRM
            block_scores = self.prm.score_blocks(current_draft)
            overall_score, _ = self.prm.score_solution(
                current_draft["prompt"], current_draft["full_response"]
            )

            # Record result
            result = RefinementResult(
                draft=current_draft,
                verification_passed=verification.passed,
                overall_score=overall_score,
                block_scores=block_scores,
                refined_blocks=None,
                iteration=iteration,
                time_taken=time.time() - start_time,
            )
            self.history.append(result)

            if verbose:
                print(f"\nIteration {iteration}:")
                print(f"  Verification: {'✓' if verification.passed else '✗'}")
                print(f"  Overall score: {overall_score:.3f}")

            # Check if we're done
            if verification.passed:
                if verbose:
                    print(f"  -> Passed! Stopping refinement.")
                break

            if iteration >= self.max_iterations:
                if verbose:
                    print(f"  -> Max iterations reached. Stopping.")
                break

            # Select blocks to refine
            target_blocks = self._select_target_blocks(block_scores)

            if not target_blocks:
                if verbose:
                    print(f"  -> No low-confidence blocks to refine. Stopping.")
                break

            if verbose:
                print(f"  -> Refining blocks: {target_blocks}")

            # Apply refinement
            start_time = time.time()
            current_draft = self.editor.refine_draft(
                draft=current_draft,
                block_indices=target_blocks,
                num_steps=self.denoising_steps,
            )

            # Update last result with refined blocks
            self.history[-1].refined_blocks = target_blocks
            self.history[-1].time_taken += time.time() - start_time

        return current_draft

    def _select_target_blocks(
        self, block_scores: List[tuple]
    ) -> List[int]:
        """Select blocks to refine based on scores."""
        # Filter by threshold
        low_conf = [
            (idx, score)
            for idx, score in block_scores
            if score < self.prm_threshold
        ]

        if not low_conf:
            return []

        # Sort by score and take lowest
        low_conf.sort(key=lambda x: x[1])
        return [idx for idx, _ in low_conf[: self.blocks_per_iteration]]

    def get_statistics(self) -> Dict:
        """Get statistics about the refinement process."""
        if not self.history:
            return {}

        total_time = sum(r.time_taken for r in self.history)
        iterations = len(self.history)

        # Score progression
        scores = [r.overall_score for r in self.history]
        score_improvement = scores[-1] - scores[0] if len(scores) > 1 else 0

        # Blocks refined
        all_refined = []
        for r in self.history:
            if r.refined_blocks:
                all_refined.extend(r.refined_blocks)

        return {
            "total_iterations": iterations,
            "total_time": total_time,
            "final_passed": self.history[-1].verification_passed,
            "initial_score": scores[0],
            "final_score": scores[-1],
            "score_improvement": score_improvement,
            "blocks_refined": len(set(all_refined)),
            "total_refinements": len(all_refined),
        }


class BeamRefinementLoop(RefinementLoop):
    """
    Refinement loop with beam search over refinement choices.

    Maintains multiple candidates and selects the best.
    """

    def __init__(self, beam_width: int = 3, **kwargs):
        super().__init__(**kwargs)
        self.beam_width = beam_width

    def run(
        self,
        initial_draft: Dict,
        problem: Dict,
        verbose: bool = False,
    ) -> Dict:
        """Run beam search refinement."""
        self.reset()

        # Initialize beam with initial draft
        beam = [(initial_draft, 0.0)]  # (draft, negative_score for min-heap behavior)

        for iteration in range(self.max_iterations):
            candidates = []

            for draft, _ in beam:
                # Verify
                verification = self.verify_fn(draft, problem)

                if verification.passed:
                    return draft

                # Score and get refinement options
                block_scores = self.prm.score_blocks(draft)
                overall_score, _ = self.prm.score_solution(
                    draft["prompt"], draft["full_response"]
                )

                # Get low-confidence blocks
                low_conf = [
                    (idx, score)
                    for idx, score in block_scores
                    if score < self.prm_threshold
                ]

                if not low_conf:
                    candidates.append((draft, overall_score))
                    continue

                # Try refining different blocks
                low_conf.sort(key=lambda x: x[1])

                for i in range(min(self.beam_width, len(low_conf))):
                    target_blocks = [low_conf[i][0]]

                    refined = self.editor.refine_draft(
                        draft=draft,
                        block_indices=target_blocks,
                        num_steps=self.denoising_steps,
                    )

                    # Score refined draft
                    refined_score, _ = self.prm.score_solution(
                        refined["prompt"], refined["full_response"]
                    )

                    candidates.append((refined, refined_score))

            if not candidates:
                break

            # Select top candidates for next iteration
            candidates.sort(key=lambda x: x[1], reverse=True)
            beam = candidates[: self.beam_width]

            if verbose:
                print(f"Iteration {iteration + 1}: {len(beam)} candidates")
                print(f"  Best score: {beam[0][1]:.3f}")

        # Return best candidate
        return beam[0][0] if beam else initial_draft
