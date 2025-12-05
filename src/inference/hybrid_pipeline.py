"""
Hybrid Pipeline - Main inference orchestration
Combines AR generation, verification, PRM scoring, and diffusion editing
"""
import torch
from typing import Dict, Optional, List, Any
from dataclasses import dataclass, field
from pathlib import Path

import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.ar_generator import ARGenerator
from models.prm import ProcessRewardModel
from models.diffusion_editor import DiffusionEditor
from models.controller import DecisionController, RefinementAction
from verifiers.code_verifier import CodeVerifier, HumanEvalVerifier
from verifiers.math_verifier import MathVerifier


@dataclass
class PipelineConfig:
    """Configuration for the hybrid pipeline."""

    # Model configs
    ar_model: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    prm_model: str = "Qwen/Qwen2.5-Math-7B-PRM800K"
    editor_model: str = "GSAI-ML/LLaDA-8B-Instruct"

    # Refinement settings
    max_refinements: int = 3
    max_regenerations: int = 2
    prm_threshold: float = 0.5
    blocks_per_iteration: int = 2
    denoising_steps: int = 8

    # Task settings
    task_type: str = "code"  # "code" or "math"
    include_cot: bool = True

    # Device settings
    device: str = "cuda"
    dtype: str = "bfloat16"

    # Sampling settings
    temperature: float = 0.0
    top_p: float = 1.0

    # Block tokenization settings (from YAML: blocks.*)
    block_size: int = 64
    block_min_size: int = 16
    block_max_size: int = 128
    block_split_by: str = "logical"  # "logical" for code, "step" for math

    # Verification settings (from YAML: verification.*)
    verification_timeout: int = 10
    verification_sandbox: str = "subprocess"  # "subprocess", "restricted", or "docker"
    verification_tolerance: float = 1e-6  # For math verification

    # System prompt (from YAML: models.ar_generator.system_prompt)
    system_prompt: Optional[str] = None

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "PipelineConfig":
        """
        Load configuration from YAML file.

        Supports inheritance via '_base_' key.

        Args:
            yaml_path: Path to YAML config file

        Returns:
            PipelineConfig instance
        """
        try:
            import yaml
        except ImportError:
            raise ImportError("PyYAML is required. Install with: pip install pyyaml")

        yaml_path = Path(yaml_path)

        with open(yaml_path, "r") as f:
            config_dict = yaml.safe_load(f)

        # Handle inheritance
        if "_base_" in config_dict:
            base_path = yaml_path.parent / config_dict.pop("_base_")
            with open(base_path, "r") as f:
                base_config = yaml.safe_load(f)
            # Merge: child overrides base
            base_config = cls._deep_merge(base_config, config_dict)
            config_dict = base_config

        # Map YAML structure to flat config
        return cls._from_nested_dict(config_dict)

    @staticmethod
    def _deep_merge(base: Dict, override: Dict) -> Dict:
        """Deep merge two dicts, with override taking precedence."""
        result = base.copy()
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = PipelineConfig._deep_merge(result[key], value)
            else:
                result[key] = value
        return result

    @classmethod
    def _from_nested_dict(cls, d: Dict) -> "PipelineConfig":
        """Convert nested YAML dict to flat PipelineConfig."""
        # Extract nested values with defaults
        models = d.get("models", {})
        refinement = d.get("refinement", {})
        blocks = d.get("blocks", {})
        verification = d.get("verification", {})
        task = d.get("task", {})

        return cls(
            # Model configs
            ar_model=models.get("ar_generator", {}).get("name", cls.ar_model),
            prm_model=models.get("prm", {}).get("name", cls.prm_model),
            editor_model=models.get("diffusion_editor", {}).get("name", cls.editor_model),
            # Refinement
            max_refinements=refinement.get("max_iterations", cls.max_refinements),
            max_regenerations=refinement.get("max_regenerations", cls.max_regenerations),
            prm_threshold=refinement.get("prm_threshold", cls.prm_threshold),
            blocks_per_iteration=refinement.get("blocks_per_iteration", cls.blocks_per_iteration),
            denoising_steps=refinement.get("denoising_steps", cls.denoising_steps),
            temperature=refinement.get("temperature", cls.temperature),
            # Task
            task_type=task.get("type", cls.task_type),
            include_cot=task.get("include_cot", cls.include_cot),
            # Blocks
            block_size=blocks.get("default_size", cls.block_size),
            block_min_size=blocks.get("min_size", cls.block_min_size),
            block_max_size=blocks.get("max_size", cls.block_max_size),
            block_split_by=blocks.get("split_by", cls.block_split_by),
            # Verification
            verification_timeout=verification.get("timeout", cls.verification_timeout),
            verification_sandbox=cls._normalize_sandbox_mode(
                verification.get(
                    "sandbox_mode",
                    verification.get("sandbox", cls.verification_sandbox),
                )
            ),
            verification_tolerance=verification.get("tolerance", cls.verification_tolerance),
            # System prompt
            system_prompt=models.get("ar_generator", {}).get("system_prompt"),
        )

    @staticmethod
    def _normalize_sandbox_mode(value: Any) -> str:
        """
        Normalize sandbox mode config to a known string value.

        Accepts:
        - str: returned lower-cased if valid
        """
        valid = {"subprocess", "restricted", "kernel"}
        if isinstance(value, str):
            lowered = value.lower()
            if lowered in valid:
                return lowered
        raise ValueError(
            f"Invalid sandbox mode '{value}'. Expected one of: {sorted(valid)}"
        )


class HybridPipeline:
    """
    Main hybrid AR-diffusion pipeline.

    Flow:
    1. Generate AR draft
    2. Verify with oracle
    3. If failed: Score with PRM, refine low-confidence blocks
    4. Re-verify and repeat until pass or budget exhausted
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.dtype = getattr(torch, config.dtype)

        # Initialize components
        print("Loading AR generator...")
        self.ar_generator = ARGenerator(
            model_name=config.ar_model,
            device=config.device,
            dtype=self.dtype,
            system_prompt=config.system_prompt,  # Wire system prompt from config
        )

        print("Loading PRM...")
        self.prm = ProcessRewardModel(
            model_name=config.prm_model,
            device=config.device,
        )

        print("Loading diffusion editor...")
        self.editor = DiffusionEditor(
            model_name=config.editor_model,
            device=config.device,
            dtype=self.dtype,
        )

        # Initialize verifier based on task with config settings
        print("Loading verifier...")
        if config.task_type == "code":
            self.verifier = HumanEvalVerifier(
                timeout=config.verification_timeout,
                sandbox_mode=config.verification_sandbox,
            )
        else:
            self.verifier = MathVerifier(
                timeout=config.verification_timeout,
                tolerance=config.verification_tolerance,
            )

        # Initialize controller
        self.controller = DecisionController(
            max_refinements=config.max_refinements,
            max_regenerations=config.max_regenerations,
            prm_threshold=config.prm_threshold,
            blocks_per_iteration=config.blocks_per_iteration,
        )

        print("Pipeline ready!")

    def generate(self, problem: Dict, verbose: bool = False) -> Dict:
        """
        Generate solution with optional refinement.

        Args:
            problem: Problem dict with 'prompt' and verification info
                     May contain '_draft' from generate_with_sampling for refinement
            verbose: Print progress

        Returns:
            Result dict with solution and metadata
        """
        # Reset controller for new problem
        self.controller.reset()

        prompt = problem.get("prompt", problem.get("question", ""))
        problem_id = problem.get("task_id", problem.get("problem_id", problem.get("id")))

        # Check if a draft was provided (from generate_with_sampling)
        provided_draft = problem.get("_draft")

        if provided_draft is not None:
            # Use the provided draft instead of generating new
            if verbose:
                print("Phase 1: Using provided draft from sampling...")
            draft = provided_draft
            draft["task_type"] = self.config.task_type
        else:
            # Phase 1: AR Draft
            if verbose:
                print("Phase 1: Generating AR draft...")

            draft = self.ar_generator.generate(
                prompt=prompt,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                include_cot=self.config.include_cot,
                task_type=self.config.task_type,
            )
            draft["task_type"] = self.config.task_type

        # Phase 2: Verification
        if verbose:
            print("Phase 2: Verifying draft...")

        verification = self._verify(draft, problem)

        # Track if the initial draft passed (before any refinement)
        initial_passed = verification.passed

        if verification.passed:
            if verbose:
                print("[OK] Draft passed verification!")
            return self._format_result(
                draft, verification, refinement_count=0, initial_passed=True, problem_id=problem_id
            )

        if verbose:
            print(f"[FAIL] Draft failed: {verification.error_message}")

        # Phase 3: Refinement Loop
        refinement_count = 0
        while True:
            # Score blocks with PRM
            block_scores = self.prm.score_blocks(draft)
            overall_score, _ = self.prm.score_solution(
                draft["prompt"], draft["full_response"]
            )

            # Get controller decision
            decision = self.controller.decide(
                verification_passed=verification.passed,
                block_scores=block_scores,
                current_score=overall_score,
            )

            if verbose:
                print(f"\nController decision: {decision.action.value}")
                print(f"Reason: {decision.reason}")

            if decision.action == RefinementAction.ACCEPT:
                break
            elif decision.action == RefinementAction.ABORT:
                if verbose:
                    print("Aborting refinement loop")
                break
            elif decision.action == RefinementAction.REGENERATE:
                if verbose:
                    print("Regenerating from scratch...")
                draft = self.ar_generator.generate(
                    prompt=prompt,
                    temperature=0.7,  # Use sampling for diversity
                    include_cot=self.config.include_cot,
                    task_type=self.config.task_type,
                )
                draft["task_type"] = self.config.task_type
            elif decision.action == RefinementAction.REFINE:
                if verbose:
                    print(f"Refining blocks: {decision.target_blocks}")

                refinement_count += 1

                # Apply diffusion refinement
                draft = self.editor.refine_draft(
                    draft=draft,
                    block_indices=decision.target_blocks,
                    num_steps=self.config.denoising_steps,
                )

            # Re-verify
            verification = self._verify(draft, problem)

            if verification.passed:
                if verbose:
                    print(f"[OK] Passed after {refinement_count} refinements!")
                break

            if verbose:
                print(f"[FAIL] Still failing: {verification.error_message}")

        return self._format_result(
            draft, verification, refinement_count, initial_passed=initial_passed, problem_id=problem_id
        )

    def _verify(self, draft: Dict, problem: Dict):
        """Run verification based on task type."""
        if self.config.task_type == "code":
            return self.verifier.verify_humaneval(
                code=draft["answer"], problem=problem
            )
        else:
            return self.verifier.verify_math(
                answer=draft["answer"],
                expected=problem.get("answer", problem.get("expected")),
            )

    def _format_result(
        self,
        draft: Dict,
        verification,
        refinement_count: int,
        initial_passed: bool = False,
        problem_id: str = None,
    ) -> Dict:
        """Format final result with problem_id for proper pass@k computation."""
        result = {
            "prompt": draft["prompt"],
            "answer": draft["answer"],
            "full_response": draft["full_response"],
            "passed": verification.passed,
            "initial_passed": initial_passed,  # Track if first attempt passed
            "refinement_count": refinement_count,
            "verification_details": {
                "passed": verification.passed,
                "num_passed": getattr(verification, "num_passed", None),
                "num_total": getattr(verification, "num_total", None),
                "error": verification.error_message
                if not verification.passed
                else None,
            },
            "blocks": draft["blocks"],
            "controller_stats": self.controller.get_stats(),
        }

        # Include problem_id for pass@k grouping
        if problem_id is not None:
            result["problem_id"] = problem_id

        return result

    def batch_generate(
        self, problems: List[Dict], verbose: bool = False
    ) -> List[Dict]:
        """Generate solutions for a batch of problems."""
        results = []
        for i, problem in enumerate(problems):
            if verbose:
                print(f"\n{'='*50}")
                print(f"Problem {i+1}/{len(problems)}")
                print(f"{'='*50}")

            result = self.generate(problem, verbose=verbose)
            results.append(result)

        return results

    def generate_with_sampling(
        self,
        problem: Dict,
        n_samples: int = 16,
        temperature: float = 0.7,
        verbose: bool = False,
    ) -> Dict:
        """
        Generate multiple samples and return the best one.

        Uses PRM for ranking if no sample passes verification.

        Returns results with proper initial_passed tracking:
        - If a sample passes verification directly, initial_passed=True
        - If refinement was needed, initial_passed=False
        """
        prompt = problem.get("prompt", problem.get("question", ""))
        problem_id = problem.get("task_id", problem.get("problem_id", problem.get("id")))

        # Generate samples
        samples = self.ar_generator.sample(
            prompt=prompt,
            n=n_samples,
            temperature=temperature,
            task_type=self.config.task_type,
        )

        # Verify each sample
        verified_samples = []
        for sample in samples:
            sample["task_type"] = self.config.task_type
            verification = self._verify(sample, problem)
            verified_samples.append((sample, verification))

        # Check if any passed
        passed_samples = [
            (s, v) for s, v in verified_samples if v.passed
        ]

        if passed_samples:
            # Return first passing sample - this passed on first try!
            best_sample, best_verification = passed_samples[0]
            return self._format_result(
                best_sample, best_verification,
                refinement_count=0,
                initial_passed=True,  # Passed without refinement
                problem_id=problem_id,
            )

        # No samples passed - use PRM to pick best and try refinement
        if verbose:
            print("No samples passed verification, using PRM to rank...")

        sample_scores = []
        for sample, _ in verified_samples:
            score, _ = self.prm.score_solution(prompt, sample["full_response"])
            sample_scores.append((sample, score))

        # Sort by score and take best
        sample_scores.sort(key=lambda x: x[1], reverse=True)
        best_sample = sample_scores[0][0]

        # Try refinement on best sample - initial_passed will be False
        # since all samples failed verification
        return self.generate(
            {**problem, "_draft": best_sample},
            verbose=verbose,
        )
