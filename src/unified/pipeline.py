from typing import Dict, List, Optional, Any

from .config import PipelineConfig, Draft
from .generator import TransformerGenerator, BaseGenerator
from .editor import TransformerDiffusionEditor, PromptFallbackEditor, BaseEditor
from .prm import PRMScorerStub
from .verifier import BaseVerifier, CodeVerifierStub, MathVerifierStub, VerificationResult
from .policy import Controller, Action
from .tokenization import BlockTokenizer


class UnifiedPipeline:
    """
    Unified AR + diffusion pipeline with on-the-fly switching.
    """

    def __init__(
        self,
        cfg: PipelineConfig,
        generator: Optional[BaseGenerator] = None,
        editor: Optional[BaseEditor] = None,
        prm: Optional[PRMScorerStub] = None,
        verifier: Optional[BaseVerifier] = None,
        controller: Optional[Controller] = None,
    ):
        self.cfg = cfg
        tokenizer = BlockTokenizer(
            default_block_size=cfg.task.block_size,
            min_block_size=cfg.task.block_min_size,
            max_block_size=cfg.task.block_max_size,
        )
        self.generator = generator or TransformerGenerator(cfg.generator, tokenizer)
        self.editor = editor or TransformerDiffusionEditor(cfg.editor, tokenizer, fallback=PromptFallbackEditor(tokenizer))
        self.prm = prm or PRMScorerStub(threshold=cfg.switching.prm_threshold)
        self.verifier = verifier or (
            CodeVerifierStub() if cfg.task.task_type == "code" else MathVerifierStub()
        )
        self.controller = controller or Controller(cfg.switching)

    def generate(
        self,
        problem: Dict[str, Any],
        verbose: bool = False,
        n_samples: int = 1,
    ) -> Dict[str, Any]:
        self.controller.reset()
        task = self.cfg.task
        prompt = problem.get("prompt", problem.get("question", ""))

        if n_samples > 1:
            return self._best_of_n(problem, prompt, n_samples, verbose)

        provided_draft = problem.get("_draft")
        draft = provided_draft or self.generator.generate(prompt=prompt, task=task)
        verification = self._verify(draft, problem)

        if verification.passed:
            return self._format_result(draft, verification, refinement_count=0, initial_passed=True)

        refinement_count = 0
        current = draft
        verification_passed = verification.passed
        overall_score, _ = self.prm.score_solution(prompt, current.full_response)
        block_scores = self.prm.score_blocks(current)

        while True:
            decision = self.controller.decide(
                verification_passed=verification_passed,
                block_scores=block_scores,
                current_score=overall_score,
            )
            if decision.action == Action.ACCEPT:
                break
            if decision.action == Action.ABORT:
                break
            if decision.action == Action.REGENERATE:
                current = self.generator.generate(
                    prompt=prompt,
                    task=task,
                    temperature=max(self.cfg.generator.temperature, 0.7),
                    top_p=self.cfg.generator.top_p,
                )
            elif decision.action == Action.REFINE:
                refinement_count += 1
                current = self.editor.refine(
                    draft=current,
                    block_indices=decision.target_blocks or [],
                    task=task,
                    num_steps=8,
                )

            verification = self._verify(current, problem)
            verification_passed = verification.passed
            if verification_passed:
                break
            overall_score, _ = self.prm.score_solution(prompt, current.full_response)
            block_scores = self.prm.score_blocks(current)

            # stop if budgets reached
            if (
                self.controller.refinement_count >= self.cfg.switching.max_refinements
                and self.controller.regeneration_count >= self.cfg.switching.max_regenerations
            ):
                break

        return self._format_result(
            current,
            verification,
            refinement_count=refinement_count,
            initial_passed=False,
        )

    def _best_of_n(
        self,
        problem: Dict[str, Any],
        prompt: str,
        n_samples: int,
        verbose: bool,
    ) -> Dict[str, Any]:
        task = self.cfg.task
        samples = self.generator.sample(prompt=prompt, task=task, n=n_samples, temperature=0.7)
        verified = [(s, self._verify(s, problem)) for s in samples]
        passing = [(s, v) for s, v in verified if v.passed]
        if passing:
            best_sample, best_verif = passing[0]
            return self._format_result(best_sample, best_verif, refinement_count=0, initial_passed=True)

        # rank by PRM
        scored = []
        for s, v in verified:
            score, _ = self.prm.score_solution(prompt, s.full_response)
            scored.append((score, s))
        scored.sort(key=lambda x: x[0], reverse=True)
        best = scored[0][1]
        return self.generate({**problem, "prompt": prompt, "_draft": best}, verbose=verbose, n_samples=1)

    def _verify(self, draft: Draft, problem: Dict[str, Any]) -> VerificationResult:
        return self.verifier.verify(draft, problem)

    def _format_result(
        self,
        draft: Draft,
        verification: VerificationResult,
        refinement_count: int,
        initial_passed: bool,
    ) -> Dict[str, Any]:
        return {
            "prompt": draft.prompt,
            "answer": draft.answer,
            "full_response": draft.full_response,
            "blocks": draft.blocks,
            "passed": verification.passed,
            "initial_passed": initial_passed,
            "refinement_count": refinement_count,
            "verification": {
                "passed": verification.passed,
                "error": verification.error,
                "details": verification.details,
            },
            "controller": self.controller.stats(),
        }

