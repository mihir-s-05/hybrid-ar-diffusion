"""
Tests for Diffusion Editor
"""
import pytest
import sys
import os
from unittest.mock import MagicMock, patch
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from models.diffusion_editor import DiffusionEditor


class TestDiffusionEditorMocked:
    """Test DiffusionEditor with mocked model."""

    @patch("models.diffusion_editor.AutoModelForCausalLM")
    @patch("models.diffusion_editor.AutoTokenizer")
    def test_refine_with_prompting(self, mock_tokenizer_cls, mock_model_cls):
        """Test refinement using prompting fallback."""
        # Setup mocks
        mock_tokenizer = MagicMock()
        mock_tokenizer_cls.from_pretrained.return_value = mock_tokenizer
        mock_tokenizer.encode.return_value = torch.tensor([[1, 2, 3, 4, 5]])
        mock_tokenizer.decode.return_value = "return a + b"
        mock_tokenizer.apply_chat_template.return_value = torch.tensor([[1, 2, 3]])
        mock_tokenizer.pad_token_id = 0
        mock_tokenizer.eos_token_id = 2

        mock_model = MagicMock()
        mock_model_cls.from_pretrained.return_value = mock_model
        mock_model.generate.return_value = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])

        # Force non-diffusion mode
        with patch("models.diffusion_editor.AutoModel") as mock_automodel:
            mock_automodel.from_pretrained.side_effect = Exception("Not a diffusion model")

            editor = DiffusionEditor(
                model_name="mock_model",
                device="cpu",
            )

        assert not editor.is_diffusion_model

        # Test refine_block
        result = editor.refine_block(
            context_before="def add(a, b):\n",
            block_to_edit="    return a - b",
            context_after="",
        )

        assert isinstance(result, str)

    @patch("models.diffusion_editor.AutoModelForCausalLM")
    @patch("models.diffusion_editor.AutoTokenizer")
    def test_refine_draft(self, mock_tokenizer_cls, mock_model_cls):
        """Test refining a draft using prompting fallback."""
        # Setup mocks
        mock_tokenizer = MagicMock()
        mock_tokenizer_cls.from_pretrained.return_value = mock_tokenizer
        mock_tokenizer.encode.return_value = torch.tensor([[1, 2, 3]])
        mock_tokenizer.decode.return_value = "fixed block"
        mock_tokenizer.apply_chat_template.return_value = torch.tensor([[1, 2, 3]])
        mock_tokenizer.pad_token_id = 0
        mock_tokenizer.eos_token_id = 2

        mock_model = MagicMock()
        mock_model_cls.from_pretrained.return_value = mock_model
        mock_model.generate.return_value = torch.tensor([[1, 2, 3, 4, 5, 6]])

        # Force non-diffusion mode by making AutoModel fail
        with patch("models.diffusion_editor.AutoModel") as mock_automodel:
            mock_automodel.from_pretrained.side_effect = Exception("Not diffusion")

            editor = DiffusionEditor(
                model_name="mock_model",
                device="cpu",
            )

        assert not editor.is_diffusion_model

        # Test draft
        draft = {
            "prompt": "Write a function to add numbers",
            "full_response": "def add(a, b):\n    return a - b",
            "answer": "def add(a, b):\n    return a - b",
            "blocks": [
                {"text": "def add(a, b):", "start_idx": 0},
                {"text": "    return a - b", "start_idx": 1},
            ],
            "task_type": "code",
        }

        # Refine block 1
        result = editor.refine_draft(
            draft=draft,
            block_indices=[1],
            num_steps=2,
        )

        assert "blocks" in result
        assert "full_response" in result
        assert result["blocks"][1].get("was_refined", False) == True
        assert "refinement_history" in result
        assert [1] in result["refinement_history"]


class TestDiffusionEditorIntegration:
    """Integration tests (require model)."""

    @pytest.mark.skip(reason="Requires GPU and model download")
    def test_real_refinement(self):
        """Test with real model - skip by default."""
        editor = DiffusionEditor(
            model_name="GSAI-ML/LLaDA-8B-Instruct",
            device="cuda",
        )

        result = editor.refine_block(
            context_before="def add(a, b):\n    '''Add two numbers'''\n",
            block_to_edit="    return a - b",  # Bug
            context_after="",
            num_steps=8,
        )

        assert isinstance(result, str)
        assert len(result) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
