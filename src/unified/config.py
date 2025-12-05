from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ModelConfig:
    """Model identifiers and basic runtime settings."""

    name: str
    revision: Optional[str] = None
    dtype: str = "bfloat16"
    device: str = "cuda"
    max_new_tokens: int = 1024
    temperature: float = 0.0
    top_p: float = 1.0
    mask_token_id: Optional[int] = None  # for diffusion


@dataclass
class TaskConfig:
    """Task-specific settings (code vs math)."""

    task_type: str = "code"  # "code" | "math"
    include_cot: bool = True
    block_size: int = 64
    block_min_size: int = 16
    block_max_size: int = 128
    block_split_by: str = "logical"  # "logical" for code, "step" for math


@dataclass
class SwitchingConfig:
    """Controller thresholds and budgets."""

    max_refinements: int = 3
    max_regenerations: int = 2
    prm_threshold: float = 0.5
    blocks_per_iteration: int = 2
    min_improvement: float = 0.05


@dataclass
class PipelineConfig:
    """Bundle all settings for the unified pipeline."""

    generator: ModelConfig
    editor: ModelConfig
    prm: ModelConfig
    verifier: ModelConfig
    task: TaskConfig = field(default_factory=TaskConfig)
    switching: SwitchingConfig = field(default_factory=SwitchingConfig)


@dataclass
class Draft:
    """Common container for a model draft."""

    prompt: str
    full_response: str
    answer: str
    blocks: List[Dict[str, Any]]
    task_type: str
    reasoning: Optional[str] = None
    refinement_history: List[List[int]] = field(default_factory=list)




