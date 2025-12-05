"""
Tests for Process Reward Model
"""
import pytest
import sys
import os
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from models.prm import ProcessRewardModel, StepScore


class TestStepScore:
    """Test StepScore dataclass."""

    def test_creation(self):
        score = StepScore(
            step_text="Step 1: Calculate 2 + 2 = 4",
            score=0.95,
            step_idx=0,
        )
        assert score.step_text == "Step 1: Calculate 2 + 2 = 4"
        assert score.score == 0.95
        assert score.step_idx == 0


class TestProcessRewardModelMocked:
    """Test PRM with mocked model (no GPU required)."""

    @patch("models.prm.AutoModelForCausalLM")
    @patch("models.prm.AutoTokenizer")
    def test_score_blocks(self, mock_tokenizer_cls, mock_model_cls):
        """Test block scoring with mocked model."""
        # Setup mocks
        mock_tokenizer = MagicMock()
        mock_tokenizer_cls.from_pretrained.return_value = mock_tokenizer
        mock_tokenizer.encode.return_value = [1, 2, 3]
        mock_tokenizer.decode.return_value = "correct"
        mock_tokenizer.apply_chat_template.return_value = MagicMock()

        mock_model = MagicMock()
        mock_model_cls.from_pretrained.return_value = mock_model

        # Create PRM instance
        prm = ProcessRewardModel(
            model_name="mock_model",
            device="cpu",
            use_token_classification=False,
        )

        # Test draft
        draft = {
            "prompt": "What is 2 + 2?",
            "blocks": [
                {"text": "Step 1: 2 + 2", "start_idx": 0},
                {"text": "Step 2: = 4", "start_idx": 1},
            ],
        }

        # Score blocks
        scores = prm.score_blocks(draft)

        assert len(scores) == 2
        assert all(isinstance(s, tuple) for s in scores)
        assert all(len(s) == 2 for s in scores)

    @patch("models.prm.AutoModelForCausalLM")
    @patch("models.prm.AutoTokenizer")
    def test_get_lowest_confidence_blocks(self, mock_tokenizer_cls, mock_model_cls):
        """Test selecting lowest confidence blocks."""
        # Setup mocks
        mock_tokenizer = MagicMock()
        mock_tokenizer_cls.from_pretrained.return_value = mock_tokenizer

        mock_model = MagicMock()
        mock_model_cls.from_pretrained.return_value = mock_model

        prm = ProcessRewardModel(
            model_name="mock_model",
            device="cpu",
            use_token_classification=False,
        )

        # Mock the score_blocks method
        prm.score_blocks = MagicMock(return_value=[
            (0, 0.9),
            (1, 0.3),  # Low confidence
            (2, 0.8),
            (3, 0.2),  # Lowest confidence
        ])

        draft = {"prompt": "test", "blocks": []}

        # Get lowest confidence blocks
        low_conf = prm.get_lowest_confidence_blocks(draft, k=2, threshold=0.5)

        assert len(low_conf) == 2
        assert 3 in low_conf  # Lowest
        assert 1 in low_conf  # Second lowest


class TestProcessRewardModelIntegration:
    """Integration tests (require model to be available)."""

    @pytest.mark.skip(reason="Requires GPU and model download")
    def test_real_scoring(self):
        """Test with real model - skip by default."""
        prm = ProcessRewardModel(
            model_name="Qwen/Qwen2.5-Math-7B-PRM800K",
            device="cuda",
        )

        question = "What is 15 + 27?"
        solution = """Step 1: Add the ones place: 5 + 7 = 12
Step 2: Write 2 and carry 1
Step 3: Add the tens place: 1 + 2 + 1 = 4
Step 4: The answer is 42"""

        overall_score, step_scores = prm.score_solution(question, solution)

        assert 0 <= overall_score <= 1
        assert len(step_scores) == 4
        for ss in step_scores:
            assert 0 <= ss.score <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
