"""Optimized prompting library using soft prompts with proper gradient flow."""

from .prompt_embeddings import OptimizablePromptEmbeddings
from .config import PromptOptimizationConfig
from .exceptions import (
    OptimizedPromptingError,
    InitializationError,
    OptimizationError,
    SerializationError,
    ModelLoadingError,
    ConfigurationError,
    UninitializedError,
)
from .model_adapters import (
    ModelType,
    ModelAdapter,
    ModelAdapterError,
    UnsupportedModelError,
    InvalidModelError,
    create_model_adapter,
    detect_model_type,
)
from .soft_prompt_optimizer import SoftPromptOptimizer

__all__ = [
    "OptimizablePromptEmbeddings",
    "PromptOptimizationConfig",
    "SoftPromptOptimizer",
    "ModelType",
    "ModelAdapter",
    "create_model_adapter",
    "detect_model_type",
    "OptimizedPromptingError",
    "InitializationError",
    "OptimizationError",
    "SerializationError",
    "ModelLoadingError",
    "ConfigurationError",
    "UninitializedError",
    "ModelAdapterError",
    "UnsupportedModelError",
    "InvalidModelError",
]