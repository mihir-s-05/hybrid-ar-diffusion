from dataclasses import dataclass
from enum import Enum
from typing import List, Tuple, Dict, Any

from .config import SwitchingConfig


class Action(Enum):
    ACCEPT = "accept"
    REFINE = "refine"
    REGENERATE = "regenerate"
    ABORT = "abort"


@dataclass
class Decision:
    action: Action
    target_blocks: List[int] = None
    reason: str = ""
    confidence: float = 0.0


class Controller:
    """
    Switching controller deciding accept / refine / regenerate / abort.
    """

    def __init__(self, cfg: SwitchingConfig):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.refinement_count = 0
        self.regeneration_count = 0
        self.score_history: List[float] = []
        self.verification_history: List[bool] = []

    def decide(
        self,
        verification_passed: bool,
        block_scores: List[Tuple[int, float]],
        current_score: float,
    ) -> Decision:
        self.verification_history.append(verification_passed)
        self.score_history.append(current_score)

        if verification_passed:
            return Decision(action=Action.ACCEPT, confidence=current_score, reason="verification passed")

        refinements_exhausted = self.refinement_count >= self.cfg.max_refinements
        regenerations_exhausted = self.regeneration_count >= self.cfg.max_regenerations

        if refinements_exhausted and regenerations_exhausted:
            return Decision(action=Action.ABORT, confidence=current_score, reason="budgets exhausted")

        if not self._is_making_progress():
            if not regenerations_exhausted:
                self.regeneration_count += 1
                return Decision(action=Action.REGENERATE, confidence=current_score, reason="stalled, regenerating")
            if refinements_exhausted:
                return Decision(action=Action.ABORT, confidence=current_score, reason="stalled and no budgets")

        target_blocks = self._select_blocks(block_scores)
        if not target_blocks:
            if not regenerations_exhausted:
                self.regeneration_count += 1
                return Decision(action=Action.REGENERATE, confidence=current_score, reason="no low-confidence blocks")
            return Decision(action=Action.ABORT, confidence=current_score, reason="no blocks and no regen budget")

        if refinements_exhausted:
            if not regenerations_exhausted:
                self.regeneration_count += 1
                return Decision(action=Action.REGENERATE, confidence=current_score, reason="refinement budget hit")
            return Decision(action=Action.ABORT, confidence=current_score, reason="all budgets hit")

        self.refinement_count += 1
        return Decision(
            action=Action.REFINE,
            target_blocks=target_blocks,
            confidence=current_score,
            reason=f"refining {target_blocks}",
        )

    def _select_blocks(self, block_scores: List[Tuple[int, float]]) -> List[int]:
        low_conf = [(i, s) for i, s in block_scores if s < self.cfg.prm_threshold]
        if not low_conf:
            return []
        low_conf.sort(key=lambda x: x[1])
        return [i for i, _ in low_conf[: self.cfg.blocks_per_iteration]]

    def _is_making_progress(self) -> bool:
        if len(self.score_history) < 2:
            return True
        delta = self.score_history[-1] - self.score_history[-2]
        if abs(delta) < self.cfg.min_improvement:
            return False
        return True

    def stats(self) -> Dict[str, Any]:
        return {
            "refinements": self.refinement_count,
            "regenerations": self.regeneration_count,
            "score_history": self.score_history,
            "verification_history": self.verification_history,
        }




