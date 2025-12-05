"""
Tests for Hybrid Pipeline
"""
import pytest
import sys
import os
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from inference.hybrid_pipeline import HybridPipeline, PipelineConfig
from models.controller import DecisionController, RefinementAction, ControllerDecision
from verifiers.base_verifier import VerificationResult


class TestPipelineConfig:
    """Test PipelineConfig dataclass."""

    def test_defaults(self):
        config = PipelineConfig()
        assert config.ar_model == "Qwen/Qwen2.5-Coder-7B-Instruct"
        assert config.max_refinements == 3
        assert config.task_type == "code"

    def test_custom_config(self):
        config = PipelineConfig(
            ar_model="custom/model",
            max_refinements=5,
            task_type="math",
        )
        assert config.ar_model == "custom/model"
        assert config.max_refinements == 5
        assert config.task_type == "math"


class TestDecisionController:
    """Test DecisionController."""

    def test_accept_on_pass(self):
        controller = DecisionController()

        decision = controller.decide(
            verification_passed=True,
            block_scores=[(0, 0.9), (1, 0.8)],
            current_score=0.85,
        )

        assert decision.action == RefinementAction.ACCEPT

    def test_refine_on_fail(self):
        controller = DecisionController(
            max_refinements=3,
            prm_threshold=0.5,
        )

        decision = controller.decide(
            verification_passed=False,
            block_scores=[(0, 0.3), (1, 0.8)],  # Block 0 is low
            current_score=0.5,
        )

        assert decision.action == RefinementAction.REFINE
        assert 0 in decision.target_blocks

    def test_abort_at_max_refinements(self):
        """Test that controller aborts when both budgets are exhausted."""
        controller = DecisionController(max_refinements=2, max_regenerations=1)

        # Exhaust both budgets
        controller.refinement_count = 2
        controller.regeneration_count = 1

        decision = controller.decide(
            verification_passed=False,
            block_scores=[(0, 0.3)],
            current_score=0.3,
        )

        assert decision.action == RefinementAction.ABORT
        assert "exhausted" in decision.reason.lower()

    def test_regenerate_when_refinements_exhausted(self):
        """Test that controller regenerates when only refinements are exhausted."""
        controller = DecisionController(max_refinements=2, max_regenerations=2)

        # Exhaust only refinement budget
        controller.refinement_count = 2
        controller.regeneration_count = 0

        decision = controller.decide(
            verification_passed=False,
            block_scores=[(0, 0.3)],
            current_score=0.3,
        )

        assert decision.action == RefinementAction.REGENERATE
        assert controller.regeneration_count == 1

    def test_regenerate_when_no_low_blocks(self):
        controller = DecisionController(prm_threshold=0.5)

        decision = controller.decide(
            verification_passed=False,
            block_scores=[(0, 0.9), (1, 0.8)],  # All high confidence
            current_score=0.85,
        )

        assert decision.action == RefinementAction.REGENERATE

    def test_stats_tracking(self):
        controller = DecisionController()

        controller.decide(
            verification_passed=False,
            block_scores=[(0, 0.3)],
            current_score=0.3,
        )

        controller.decide(
            verification_passed=True,
            block_scores=[(0, 0.9)],
            current_score=0.9,
        )

        stats = controller.get_stats()
        assert len(stats["score_history"]) == 2
        assert len(stats["verification_history"]) == 2
        assert stats["final_passed"] == True


class TestHybridPipelineMocked:
    """Test HybridPipeline with mocked components."""

    def test_generate_passes_first_try(self):
        """Test when AR draft passes immediately."""
        # Create mocked pipeline
        with patch.multiple(
            "inference.hybrid_pipeline",
            ARGenerator=MagicMock,
            ProcessRewardModel=MagicMock,
            DiffusionEditor=MagicMock,
            HumanEvalVerifier=MagicMock,
        ):
            config = PipelineConfig()

            # Create pipeline with mocks
            pipeline = HybridPipeline.__new__(HybridPipeline)
            pipeline.config = config

            # Mock components
            pipeline.ar_generator = MagicMock()
            pipeline.ar_generator.generate.return_value = {
                "prompt": "test",
                "full_response": "def add(a, b): return a + b",
                "answer": "def add(a, b): return a + b",
                "blocks": [{"text": "def add(a, b): return a + b", "start_idx": 0}],
            }

            pipeline.verifier = MagicMock()
            pipeline.verifier.verify_humaneval.return_value = VerificationResult(
                passed=True,
                num_passed=1,
                num_total=1,
            )

            pipeline.prm = MagicMock()
            pipeline.editor = MagicMock()
            pipeline.controller = DecisionController()

            # Run generate
            problem = {"prompt": "Write add function", "test": "assert add(1,2)==3"}
            result = pipeline.generate(problem, verbose=False)

            assert result["passed"]
            assert result["refinement_count"] == 0

    def test_generate_with_refinement(self):
        """Test when refinement is needed."""
        with patch.multiple(
            "inference.hybrid_pipeline",
            ARGenerator=MagicMock,
            ProcessRewardModel=MagicMock,
            DiffusionEditor=MagicMock,
            HumanEvalVerifier=MagicMock,
        ):
            config = PipelineConfig(max_refinements=2)

            pipeline = HybridPipeline.__new__(HybridPipeline)
            pipeline.config = config
            pipeline.dtype = MagicMock()

            # Mock AR generator
            pipeline.ar_generator = MagicMock()
            pipeline.ar_generator.generate.return_value = {
                "prompt": "test",
                "full_response": "def add(a, b): return a - b",  # Bug
                "answer": "def add(a, b): return a - b",
                "blocks": [{"text": "def add(a, b): return a - b", "start_idx": 0}],
            }

            # Mock verifier - fails first, passes after refinement
            pipeline.verifier = MagicMock()
            call_count = [0]

            def mock_verify(*args, **kwargs):
                call_count[0] += 1
                if call_count[0] <= 1:
                    return VerificationResult(
                        passed=False,
                        num_passed=0,
                        num_total=1,
                        error_message="AssertionError",
                    )
                return VerificationResult(passed=True, num_passed=1, num_total=1)

            pipeline.verifier.verify_humaneval.side_effect = mock_verify

            # Mock PRM
            pipeline.prm = MagicMock()
            pipeline.prm.score_blocks.return_value = [(0, 0.3)]
            pipeline.prm.score_solution.return_value = (0.3, [])

            # Mock editor
            pipeline.editor = MagicMock()
            pipeline.editor.refine_draft.return_value = {
                "prompt": "test",
                "full_response": "def add(a, b): return a + b",  # Fixed
                "answer": "def add(a, b): return a + b",
                "blocks": [{"text": "def add(a, b): return a + b", "start_idx": 0}],
                "refinement_history": [[0]],
            }

            pipeline.controller = DecisionController(
                max_refinements=2,
                prm_threshold=0.5,
            )

            # Run
            problem = {"prompt": "Write add", "test": "assert add(1,2)==3"}
            result = pipeline.generate(problem, verbose=False)

            assert result["passed"]
            assert result["refinement_count"] >= 1


class TestHybridPipelineIntegration:
    """Integration tests (require models)."""

    @pytest.mark.skip(reason="Requires GPU and model downloads")
    def test_real_pipeline(self):
        """Test with real models - skip by default."""
        config = PipelineConfig(
            ar_model="Qwen/Qwen2.5-Coder-7B-Instruct",
            prm_model="Qwen/Qwen2.5-Math-7B-PRM800K",
            editor_model="GSAI-ML/LLaDA-8B-Instruct",
            max_refinements=3,
        )

        pipeline = HybridPipeline(config)

        problem = {
            "prompt": """def has_close_elements(numbers, threshold):
    '''Check if any two numbers are closer than threshold'''
""",
            "test": "assert has_close_elements([1.0, 2.0, 3.0], 0.5) == False",
            "entry_point": "has_close_elements",
        }

        result = pipeline.generate(problem, verbose=True)
        assert "passed" in result
        assert "answer" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
