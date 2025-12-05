"""
Dataset Loaders - HuggingFace dataset wrappers for code and math tasks
"""
from typing import List, Dict, Optional, Iterator
from abc import ABC, abstractmethod

try:
    from datasets import load_dataset as hf_load_dataset
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False


class BaseDatasetLoader(ABC):
    """Abstract base class for dataset loaders."""

    def __init__(self, split: str = "test"):
        self.split = split
        self._dataset = None

    @abstractmethod
    def load(self) -> List[Dict]:
        """Load the dataset and return as list of problems."""
        pass

    @abstractmethod
    def format_problem(self, item: Dict) -> Dict:
        """Format a single item into standard problem format."""
        pass

    def __iter__(self) -> Iterator[Dict]:
        """Iterate over problems."""
        if self._dataset is None:
            self.load()
        for item in self._dataset:
            yield self.format_problem(item)

    def __len__(self) -> int:
        """Return number of problems."""
        if self._dataset is None:
            self.load()
        return len(self._dataset)


class HumanEvalLoader(BaseDatasetLoader):
    """Loader for HumanEval dataset."""

    def __init__(self, split: str = "test"):
        super().__init__(split)
        self.dataset_name = "openai/openai_humaneval"

    def load(self) -> List[Dict]:
        """Load HumanEval dataset."""
        if not HF_AVAILABLE:
            raise ImportError("datasets library not available")

        self._dataset = hf_load_dataset(self.dataset_name, split=self.split)
        return [self.format_problem(item) for item in self._dataset]

    def format_problem(self, item: Dict) -> Dict:
        """Format HumanEval problem."""
        return {
            "task_id": item.get("task_id", ""),
            "prompt": item.get("prompt", ""),
            "canonical_solution": item.get("canonical_solution", ""),
            "test": item.get("test", ""),
            "entry_point": item.get("entry_point", ""),
            "task_type": "code",
        }


class MBPPLoader(BaseDatasetLoader):
    """Loader for MBPP dataset."""

    def __init__(self, split: str = "test"):
        super().__init__(split)
        self.dataset_name = "google-research-datasets/mbpp"

    def load(self) -> List[Dict]:
        """Load MBPP dataset."""
        if not HF_AVAILABLE:
            raise ImportError("datasets library not available")

        self._dataset = hf_load_dataset(self.dataset_name, split=self.split)
        return [self.format_problem(item) for item in self._dataset]

    def format_problem(self, item: Dict) -> Dict:
        """Format MBPP problem."""
        return {
            "task_id": item.get("task_id", ""),
            "prompt": item.get("text", item.get("prompt", "")),
            "code": item.get("code", ""),
            "test_list": item.get("test_list", []),
            "test_setup_code": item.get("test_setup_code", ""),
            "task_type": "code",
        }


class GSM8KLoader(BaseDatasetLoader):
    """Loader for GSM8K dataset."""

    def __init__(self, split: str = "test"):
        super().__init__(split)
        self.dataset_name = "openai/gsm8k"
        self.config_name = "main"

    def load(self) -> List[Dict]:
        """Load GSM8K dataset."""
        if not HF_AVAILABLE:
            raise ImportError("datasets library not available")

        self._dataset = hf_load_dataset(
            self.dataset_name, self.config_name, split=self.split
        )
        return [self.format_problem(item) for item in self._dataset]

    def format_problem(self, item: Dict) -> Dict:
        """Format GSM8K problem."""
        answer_text = item.get("answer", "")

        # Extract numeric answer after ####
        numeric_answer = ""
        if "####" in answer_text:
            numeric_answer = answer_text.split("####")[-1].strip()

        return {
            "question": item.get("question", ""),
            "prompt": item.get("question", ""),  # Alias for consistency
            "answer": answer_text,
            "expected": numeric_answer,
            "task_type": "math",
        }


class MathLoader(BaseDatasetLoader):
    """Loader for MATH (competition math) dataset."""

    def __init__(self, split: str = "test"):
        super().__init__(split)
        self.dataset_name = "hendrycks/competition_math"

    def load(self) -> List[Dict]:
        """Load MATH dataset."""
        if not HF_AVAILABLE:
            raise ImportError("datasets library not available")

        self._dataset = hf_load_dataset(self.dataset_name, split=self.split)
        return [self.format_problem(item) for item in self._dataset]

    def format_problem(self, item: Dict) -> Dict:
        """Format MATH problem."""
        import re

        solution = item.get("solution", "")

        # Extract boxed answer
        boxed_match = re.search(r"\\boxed\{([^}]+)\}", solution)
        expected = boxed_match.group(1) if boxed_match else ""

        return {
            "problem": item.get("problem", ""),
            "prompt": item.get("problem", ""),  # Alias
            "solution": solution,
            "expected": expected,
            "level": item.get("level", ""),
            "type": item.get("type", ""),
            "task_type": "math",
        }


class MathShepherdLoader(BaseDatasetLoader):
    """Loader for Math-Shepherd PRM training dataset."""

    def __init__(self, split: str = "train"):
        super().__init__(split)
        self.dataset_name = "peiyi9979/math-shepherd-mistral-7b-prm"

    def load(self) -> List[Dict]:
        """Load Math-Shepherd dataset."""
        if not HF_AVAILABLE:
            raise ImportError("datasets library not available")

        self._dataset = hf_load_dataset(self.dataset_name, split=self.split)
        return [self.format_problem(item) for item in self._dataset]

    def format_problem(self, item: Dict) -> Dict:
        """Format Math-Shepherd problem with step labels."""
        return {
            "question": item.get("input", ""),
            "prompt": item.get("input", ""),
            "process": item.get("output", ""),
            "label": item.get("label", ""),
            "task_type": "prm_training",
        }


def load_dataset(
    dataset_name: str,
    split: str = "test",
    **kwargs,
) -> BaseDatasetLoader:
    """
    Factory function to load datasets by name.

    Args:
        dataset_name: Name of the dataset (humaneval, mbpp, gsm8k, math)
        split: Dataset split to load
        **kwargs: Additional arguments for the loader

    Returns:
        Dataset loader instance
    """
    loaders = {
        "humaneval": HumanEvalLoader,
        "mbpp": MBPPLoader,
        "gsm8k": GSM8KLoader,
        "math": MathLoader,
        "math_shepherd": MathShepherdLoader,
    }

    dataset_name_lower = dataset_name.lower().replace("-", "_")

    if dataset_name_lower not in loaders:
        raise ValueError(
            f"Unknown dataset: {dataset_name}. "
            f"Available: {list(loaders.keys())}"
        )

    loader = loaders[dataset_name_lower](split=split)
    loader.load()
    return loader
