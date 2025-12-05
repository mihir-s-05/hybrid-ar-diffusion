from typing import List, Tuple
import math

from .config import Draft


class PRMScorerStub:
    """
    Lightweight PRM scorer stub.

    For real use, plug a trained transformer encoder + MLP head.
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def score_solution(self, prompt: str, full_response: str) -> Tuple[float, List[Tuple[int, float]]]:
        # Heuristic: shorter responses score higher; normalize to (0,1].
        length = max(1, len(full_response.split()))
        score = 1.0 / math.log(length + 2)
        return score, []

    def score_blocks(self, draft: Draft) -> List[Tuple[int, float]]:
        scores: List[Tuple[int, float]] = []
        for block in draft.blocks:
            text = block.get("text", "")
            length = max(1, len(text.split()))
            score = 1.0 / math.log(length + 2)
            scores.append((block.get("start_idx", len(scores)), score))
        return scores

    def lowest_confidence(self, draft: Draft, k: int = 2) -> List[int]:
        block_scores = self.score_blocks(draft)
        block_scores.sort(key=lambda x: x[1])
        return [idx for idx, _ in block_scores[:k]]




