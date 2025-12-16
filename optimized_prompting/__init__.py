# Import compute_loss from old module (still needed)
from .prompt_activations import compute_loss

# Import refactored OptimizablePromptEmbeddings from new module
from .prompt_embeddings import OptimizablePromptEmbeddings

# Import new refactored components
from .activation_manager import ActivationManager, ActivationState
from .config import PromptOptimizationConfig
from .exceptions import (
    OptimizedPromptingError,
    InitializationError,
    ActivationError,
    OptimizationError,
    SerializationError,
    ModelLoadingError,
    TokenizationError,
    DecodingError,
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
from .prompt_optimizer import PromptOptimizer
from .text_decoder import TextDecoder

__all__ = [
    # Legacy exports for backward compatibility
    "OptimizablePromptEmbeddings",
    "compute_loss",
    # New refactored components
    "ActivationManager",
    "ActivationState",
    "PromptOptimizationConfig",
    "ModelType",
    "ModelAdapter",
    "PromptOptimizer",
    "TextDecoder",
    "create_model_adapter",
    "detect_model_type",
    # Exceptions
    "OptimizedPromptingError",
    "InitializationError",
    "ActivationError",
    "OptimizationError",
    "SerializationError",
    "ModelLoadingError",
    "TokenizationError",
    "DecodingError",
    "ConfigurationError",
    "UninitializedError",
    "ModelAdapterError",
    "UnsupportedModelError",
    "InvalidModelError",
]
