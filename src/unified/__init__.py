"""
Unified transformer AR + diffusion skeleton.

This package provides interfaces and lightweight stubs for:
- Autoregressive transformer generation
- Transformer-based diffusion-style refinement
- Switching controller and pipeline wiring
"""

from .config import (
    ModelConfig,
    TaskConfig,
    SwitchingConfig,
    PipelineConfig,
    Draft,
)
from .pipeline import UnifiedPipeline

__all__ = [
    "ModelConfig",
    "TaskConfig",
    "SwitchingConfig",
    "PipelineConfig",
    "Draft",
    "UnifiedPipeline",
]




