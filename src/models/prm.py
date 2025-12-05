"""
Process Reward Model - Step-level scoring for reasoning
Based on TRL's PRMTrainer
"""
import torch
import torch.nn.functional as F
from transformers import AutoModelForTokenClassification, AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class StepScore:
    """Score for a single reasoning step."""

    step_text: str
    score: float
    step_idx: int


class ProcessRewardModel:
    """Process Reward Model for step-level verification."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-Math-7B-PRM800K",
        device: str = "cuda",
        step_separator: str = "\n",
        use_token_classification: bool = False,
    ):
        self.device = device
        self.step_separator = step_separator
        self.use_token_classification = use_token_classification

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if use_token_classification:
            # Use token classification head for step-level scoring
            self.model = AutoModelForTokenClassification.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
                num_labels=2,  # positive/negative
            )
        else:
            # Use causal LM with prompting for scoring
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )

        self.model.eval()

        # Step separator token for Qwen PRM
        self.step_token = "<extra_0>"
        if self.step_token in self.tokenizer.get_vocab():
            self.step_token_id = self.tokenizer.encode(
                self.step_token, add_special_tokens=False
            )[0]
        else:
            self.step_token_id = None

    def score_solution(
        self,
        question: str,
        solution: str,
    ) -> Tuple[float, List[StepScore]]:
        """
        Score a complete solution step by step.

        Returns:
            overall_score: Product of all step scores
            step_scores: List of individual step scores
        """
        # Split solution into steps
        steps = [
            s.strip() for s in solution.split(self.step_separator) if s.strip()
        ]

        if not steps:
            return 0.0, []

        if self.use_token_classification and self.step_token_id is not None:
            return self._score_with_token_classification(question, steps)
        else:
            return self._score_with_prompting(question, steps)

    def _score_with_token_classification(
        self, question: str, steps: List[str]
    ) -> Tuple[float, List[StepScore]]:
        """Score using token classification approach."""
        # Format for PRM
        formatted_solution = self.step_token.join(steps) + self.step_token

        messages = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": formatted_solution},
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages, return_tensors="pt", add_generation_prompt=False
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids=inputs)
            logits = outputs.logits  # (batch, seq_len, num_labels)

        # Find step token positions
        step_positions = (inputs == self.step_token_id).nonzero(as_tuple=True)[1]

        # Extract scores at step positions
        step_scores = []
        for i, (pos, step_text) in enumerate(zip(step_positions, steps)):
            step_logits = logits[0, pos]
            probs = F.softmax(step_logits, dim=-1)
            positive_prob = probs[1].item()  # Assuming label 1 = positive

            step_scores.append(
                StepScore(step_text=step_text, score=positive_prob, step_idx=i)
            )

        # Overall score = product of step scores
        overall_score = 1.0
        for ss in step_scores:
            overall_score *= ss.score

        return overall_score, step_scores

    def _score_with_prompting(
        self, question: str, steps: List[str]
    ) -> Tuple[float, List[StepScore]]:
        """Score using prompting approach (for models without PRM training)."""
        step_scores = []

        for i, step in enumerate(steps):
            # Build context up to this step
            context_steps = steps[: i + 1]
            context = self.step_separator.join(context_steps)

            # Create scoring prompt
            scoring_prompt = f"""Question: {question}

Solution so far:
{context}

Is this reasoning step correct? Answer with just 'correct' or 'incorrect'."""

            messages = [
                {
                    "role": "system",
                    "content": "You are a helpful assistant that evaluates mathematical reasoning steps.",
                },
                {"role": "user", "content": scoring_prompt},
            ]

            inputs = self.tokenizer.apply_chat_template(
                messages, return_tensors="pt", add_generation_prompt=True
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_new_tokens=10,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            response = self.tokenizer.decode(
                outputs[0][inputs.shape[1] :], skip_special_tokens=True
            ).lower()

            # Parse response
            if "correct" in response and "incorrect" not in response:
                score = 0.9
            elif "incorrect" in response:
                score = 0.1
            else:
                score = 0.5  # Uncertain

            step_scores.append(
                StepScore(step_text=step, score=score, step_idx=i)
            )

        # Overall score = product of step scores
        overall_score = 1.0
        for ss in step_scores:
            overall_score *= ss.score

        return overall_score, step_scores

    def score_blocks(
        self,
        draft: Dict,
    ) -> List[Tuple[int, float]]:
        """
        Score each block in a draft.

        Returns list of (block_idx, score) tuples.
        """
        question = draft["prompt"]
        blocks = draft["blocks"]

        block_scores = []
        for block in blocks:
            # Score this block in context
            _, step_scores = self.score_solution(question, block["text"])

            # Average score for this block
            if step_scores:
                avg_score = sum(ss.score for ss in step_scores) / len(step_scores)
            else:
                avg_score = 0.5  # Default score for empty blocks

            block_scores.append((block["start_idx"], avg_score))

        return block_scores

    def get_lowest_confidence_blocks(
        self, draft: Dict, k: int = 2, threshold: float = 0.5
    ) -> List[int]:
        """Return indices of k lowest-confidence blocks below threshold."""
        block_scores = self.score_blocks(draft)

        # Filter by threshold and sort
        low_conf = [
            (idx, score) for idx, score in block_scores if score < threshold
        ]
        low_conf.sort(key=lambda x: x[1])

        return [idx for idx, _ in low_conf[:k]]

    def rank_solutions(
        self, question: str, solutions: List[str]
    ) -> List[Tuple[int, float]]:
        """
        Rank multiple solutions by their overall scores.

        Returns list of (solution_idx, score) tuples sorted by score descending.
        """
        scores = []
        for i, solution in enumerate(solutions):
            overall_score, _ = self.score_solution(question, solution)
            scores.append((i, overall_score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores

    def best_of_n(
        self, question: str, solutions: List[str]
    ) -> Tuple[str, float]:
        """
        Select the best solution from n candidates.

        Returns the best solution and its score.
        """
        ranking = self.rank_solutions(question, solutions)
        best_idx, best_score = ranking[0]
        return solutions[best_idx], best_score
