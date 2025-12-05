"""
Wrong-Right Collector - Collect training pairs for diffusion editor
Generates (wrong, right) pairs by sampling and filtering with verification
"""
import json
import os
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from tqdm import tqdm
import random


@dataclass
class WrongRightPair:
    """A single wrong->right training pair."""

    problem_id: str
    prompt: str
    wrong_solution: str
    right_solution: str
    wrong_blocks: List[Dict]
    right_blocks: List[Dict]
    error_type: Optional[str] = None
    error_message: Optional[str] = None


class WrongRightCollector:
    """
    Collect wrong->right training pairs for diffusion editor.

    Uses an AR model to generate samples, verifies them,
    and pairs wrong solutions with correct ones.
    """

    def __init__(
        self,
        ar_generator,
        verifier,
        output_dir: str = "./data/wrong_right_pairs",
        samples_per_problem: int = 16,
        temperature: float = 0.7,
    ):
        self.ar_generator = ar_generator
        self.verifier = verifier
        self.output_dir = output_dir
        self.samples_per_problem = samples_per_problem
        self.temperature = temperature

        os.makedirs(output_dir, exist_ok=True)

    def collect_from_dataset(
        self,
        dataset,
        task_type: str = "code",
        max_problems: Optional[int] = None,
        verbose: bool = True,
    ) -> List[WrongRightPair]:
        """
        Collect wrong->right pairs from a dataset.

        Args:
            dataset: Dataset loader or list of problems
            task_type: "code" or "math"
            max_problems: Maximum number of problems to process
            verbose: Print progress

        Returns:
            List of WrongRightPair objects
        """
        all_pairs = []
        problems = list(dataset)

        if max_problems:
            problems = problems[:max_problems]

        iterator = tqdm(problems, desc="Collecting pairs") if verbose else problems

        for problem in iterator:
            pairs = self.collect_from_problem(problem, task_type)
            all_pairs.extend(pairs)

            if verbose and len(pairs) > 0:
                tqdm.write(f"  Found {len(pairs)} pairs for {problem.get('task_id', 'unknown')}")

        # Save to disk
        self._save_pairs(all_pairs)

        return all_pairs

    def collect_from_problem(
        self,
        problem: Dict,
        task_type: str = "code",
    ) -> List[WrongRightPair]:
        """
        Collect wrong->right pairs from a single problem.

        Args:
            problem: Problem dict
            task_type: "code" or "math"

        Returns:
            List of WrongRightPair objects
        """
        prompt = problem.get("prompt", problem.get("question", ""))
        problem_id = problem.get("task_id", problem.get("problem_id", "unknown"))

        # Generate samples
        samples = self.ar_generator.sample(
            prompt=prompt,
            n=self.samples_per_problem,
            temperature=self.temperature,
            task_type=task_type,
        )

        # Verify each sample
        wrong_samples = []
        right_samples = []

        for sample in samples:
            sample["task_type"] = task_type
            verification = self._verify(sample, problem, task_type)

            if verification.passed:
                right_samples.append(sample)
            else:
                wrong_samples.append({
                    "sample": sample,
                    "error_type": verification.error_type,
                    "error_message": verification.error_message,
                })

        # Create pairs
        pairs = []

        if not right_samples:
            # No correct samples - use canonical solution if available
            canonical = problem.get("canonical_solution", problem.get("solution"))
            if canonical:
                right_sample = {
                    "full_response": canonical,
                    "answer": canonical,
                    "blocks": self._split_into_blocks(canonical, task_type),
                }
                right_samples = [right_sample]

        if not right_samples or not wrong_samples:
            return pairs

        # Pair each wrong sample with a random right sample
        for wrong_info in wrong_samples:
            wrong_sample = wrong_info["sample"]
            right_sample = random.choice(right_samples)

            pair = WrongRightPair(
                problem_id=problem_id,
                prompt=prompt,
                wrong_solution=wrong_sample["full_response"],
                right_solution=right_sample["full_response"],
                wrong_blocks=wrong_sample.get("blocks", []),
                right_blocks=right_sample.get("blocks", []),
                error_type=wrong_info.get("error_type"),
                error_message=wrong_info.get("error_message"),
            )
            pairs.append(pair)

        return pairs

    def _verify(self, sample: Dict, problem: Dict, task_type: str):
        """Verify a sample against the problem."""
        if task_type == "code":
            return self.verifier.verify_humaneval(
                code=sample["answer"],
                problem=problem,
            )
        else:
            return self.verifier.verify_math(
                answer=sample["answer"],
                expected=problem.get("expected", problem.get("answer")),
            )

    def _split_into_blocks(
        self,
        text: str,
        task_type: str,
        block_size: int = 64,
    ) -> List[Dict]:
        """Split text into blocks."""
        blocks = []

        if task_type == "code":
            lines = text.split("\n")
            current_block = []

            for line in lines:
                current_block.append(line)
                if len("\n".join(current_block)) > block_size:
                    blocks.append({
                        "text": "\n".join(current_block),
                        "start_idx": len(blocks),
                    })
                    current_block = []

            if current_block:
                blocks.append({
                    "text": "\n".join(current_block),
                    "start_idx": len(blocks),
                })
        else:
            steps = [s.strip() for s in text.split("\n") if s.strip()]
            for i, step in enumerate(steps):
                blocks.append({
                    "text": step,
                    "start_idx": i,
                })

        return blocks

    def _save_pairs(self, pairs: List[WrongRightPair]):
        """Save pairs to disk."""
        output_path = os.path.join(self.output_dir, "pairs.jsonl")

        with open(output_path, "w") as f:
            for pair in pairs:
                f.write(json.dumps(asdict(pair)) + "\n")

        print(f"Saved {len(pairs)} pairs to {output_path}")

    def load_pairs(self) -> List[WrongRightPair]:
        """Load pairs from disk."""
        output_path = os.path.join(self.output_dir, "pairs.jsonl")

        if not os.path.exists(output_path):
            return []

        pairs = []
        with open(output_path, "r") as f:
            for line in f:
                data = json.loads(line)
                pairs.append(WrongRightPair(**data))

        return pairs


class BlockAlignedCollector(WrongRightCollector):
    """
    Collector that aligns blocks between wrong and right solutions.

    Useful for training the diffusion editor to fix specific blocks.
    """

    def collect_from_problem(
        self,
        problem: Dict,
        task_type: str = "code",
    ) -> List[WrongRightPair]:
        """Collect pairs with aligned blocks."""
        pairs = super().collect_from_problem(problem, task_type)

        # Align blocks between wrong and right
        for pair in pairs:
            pair.wrong_blocks, pair.right_blocks = self._align_blocks(
                pair.wrong_blocks,
                pair.right_blocks,
            )

        return pairs

    def _align_blocks(
        self,
        wrong_blocks: List[Dict],
        right_blocks: List[Dict],
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Align blocks using simple LCS-like approach.

        Returns aligned block lists with same length.
        """
        # Simple padding approach for now
        max_len = max(len(wrong_blocks), len(right_blocks))

        while len(wrong_blocks) < max_len:
            wrong_blocks.append({"text": "", "start_idx": len(wrong_blocks)})

        while len(right_blocks) < max_len:
            right_blocks.append({"text": "", "start_idx": len(right_blocks)})

        return wrong_blocks, right_blocks
