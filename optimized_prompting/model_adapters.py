"""
Model adapter classes for different transformer architectures.

This module provides a uniform interface for accessing model internals
across different transformer architectures (Llama, GPT2, OPT, BERT, etc.).
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import List, Optional, Type, Dict
import torch
import torch.nn as nn


class ModelType(Enum):
    """Supported model types."""
    LLAMA = "llama"
    OPT = "opt"
    GPT2 = "gpt2"
    BERT = "bert"
    DUMMY = "dummy"


class ModelAdapterError(Exception):
    """Base exception for model adapter errors."""
    pass


class UnsupportedModelError(ModelAdapterError):
    """Raised when a model architecture is not supported."""
    pass


class InvalidModelError(ModelAdapterError):
    """Raised when an invalid model is provided to an adapter."""
    pass


class ModelAdapter(ABC):
    """
    Abstract base class for model adapters.

    Provides a uniform interface for accessing model components
    across different transformer architectures.
    """

    def __init__(self, model: Optional[nn.Module]):
        """
        Initialize the adapter with a model.

        Args:
            model: The model to adapt. Can be None for dummy adapters.

        Raises:
            InvalidModelError: If the model is invalid for this adapter type.
        """
        self.model = model
        self._validate_model(model)

    @abstractmethod
    def _validate_model(self, model: Optional[nn.Module]) -> None:
        """
        Validate that the model is appropriate for this adapter.

        Args:
            model: The model to validate.

        Raises:
            InvalidModelError: If the model is invalid.
        """
        pass

    @abstractmethod
    def get_layers(self) -> List[nn.Module]:
        """
        Get the transformer layers from the model.

        Returns:
            List of transformer layer modules.
        """
        pass

    @abstractmethod
    def get_embedding_layer(self) -> nn.Module:
        """
        Get the embedding layer from the model.

        Returns:
            The embedding layer module.
        """
        pass

    @abstractmethod
    def get_lm_head(self) -> Optional[nn.Module]:
        """
        Get the language modeling head from the model.

        Returns:
            The LM head module, or None if not available.
        """
        pass

    @abstractmethod
    def get_hidden_size(self) -> int:
        """
        Get the hidden size of the model.

        Returns:
            The hidden dimension size.
        """
        pass

    @abstractmethod
    def get_num_layers(self) -> int:
        """
        Get the number of transformer layers.

        Returns:
            The number of layers.
        """
        pass


class LlamaModelAdapter(ModelAdapter):
    """Adapter for Llama-style models."""

    def _validate_model(self, model: Optional[nn.Module]) -> None:
        if model is None:
            raise InvalidModelError("LlamaModelAdapter requires a model instance")
        if not (hasattr(model, "model") and hasattr(model.model, "layers")):
            raise InvalidModelError(
                f"Model {type(model).__name__} does not appear to be a Llama-style model"
            )

    def get_layers(self) -> List[nn.Module]:
        return list(self.model.model.layers)

    def get_embedding_layer(self) -> nn.Module:
        return self.model.model.embed_tokens

    def get_lm_head(self) -> Optional[nn.Module]:
        if hasattr(self.model, "lm_head"):
            return self.model.lm_head
        return None

    def get_hidden_size(self) -> int:
        return self.model.config.hidden_size

    def get_num_layers(self) -> int:
        return self.model.config.num_hidden_layers


class OptModelAdapter(ModelAdapter):
    """Adapter for OPT-style models."""

    def _validate_model(self, model: Optional[nn.Module]) -> None:
        if model is None:
            raise InvalidModelError("OptModelAdapter requires a model instance")
        if not (
            hasattr(model, "model")
            and hasattr(model.model, "decoder")
            and hasattr(model.model.decoder, "layers")
        ):
            raise InvalidModelError(
                f"Model {type(model).__name__} does not appear to be an OPT-style model"
            )

    def get_layers(self) -> List[nn.Module]:
        return list(self.model.model.decoder.layers)

    def get_embedding_layer(self) -> nn.Module:
        return self.model.model.decoder.embed_tokens

    def get_lm_head(self) -> Optional[nn.Module]:
        if hasattr(self.model, "lm_head"):
            return self.model.lm_head
        return None

    def get_hidden_size(self) -> int:
        return self.model.config.hidden_size

    def get_num_layers(self) -> int:
        return self.model.config.num_hidden_layers


class GPT2ModelAdapter(ModelAdapter):
    """Adapter for GPT2-style models."""

    def _validate_model(self, model: Optional[nn.Module]) -> None:
        if model is None:
            raise InvalidModelError("GPT2ModelAdapter requires a model instance")
        if not (hasattr(model, "transformer") and hasattr(model.transformer, "h")):
            raise InvalidModelError(
                f"Model {type(model).__name__} does not appear to be a GPT2-style model"
            )

    def get_layers(self) -> List[nn.Module]:
        return list(self.model.transformer.h)

    def get_embedding_layer(self) -> nn.Module:
        return self.model.transformer.wte

    def get_lm_head(self) -> Optional[nn.Module]:
        if hasattr(self.model, "lm_head"):
            return self.model.lm_head
        return None

    def get_hidden_size(self) -> int:
        return self.model.config.hidden_size

    def get_num_layers(self) -> int:
        return self.model.config.n_layer


class BertModelAdapter(ModelAdapter):
    """Adapter for BERT-style models."""

    def _validate_model(self, model: Optional[nn.Module]) -> None:
        if model is None:
            raise InvalidModelError("BertModelAdapter requires a model instance")
        if not (
            hasattr(model, "bert")
            and hasattr(model.bert, "encoder")
            and hasattr(model.bert.encoder, "layer")
        ):
            raise InvalidModelError(
                f"Model {type(model).__name__} does not appear to be a BERT-style model"
            )

    def get_layers(self) -> List[nn.Module]:
        return list(self.model.bert.encoder.layer)

    def get_embedding_layer(self) -> nn.Module:
        return self.model.bert.embeddings

    def get_lm_head(self) -> Optional[nn.Module]:
        # BERT models typically don't have an LM head in the base model
        if hasattr(self.model, "cls"):
            return self.model.cls
        return None

    def get_hidden_size(self) -> int:
        return self.model.config.hidden_size

    def get_num_layers(self) -> int:
        return self.model.config.num_hidden_layers


class DummyModelAdapter(ModelAdapter):
    """
    Adapter for dummy/mock models used in testing.

    This adapter doesn't require a real model and provides
    synthetic values for testing purposes.
    """

    def __init__(self, model: Optional[nn.Module],
                 hidden_size: int = 128,
                 num_layers: int = 4,
                 vocab_size: int = 1000):
        """
        Initialize dummy adapter.

        Args:
            model: Must be None for dummy adapter.
            hidden_size: Hidden dimension size for dummy model.
            num_layers: Number of layers for dummy model.
            vocab_size: Vocabulary size for dummy embeddings.

        Raises:
            InvalidModelError: If model is not None.
        """
        super().__init__(model)
        self._hidden_size = hidden_size
        self._num_layers = num_layers
        self._vocab_size = vocab_size
        # Create dummy embedding weight tensor
        self._dummy_embeddings = nn.Parameter(
            torch.randn(vocab_size, hidden_size)
        )

    def _validate_model(self, model: Optional[nn.Module]) -> None:
        if model is not None:
            raise InvalidModelError(
                "DummyModelAdapter expects model=None, "
                f"but got {type(model).__name__}"
            )

    def get_layers(self) -> List[nn.Module]:
        # Return empty list for dummy model
        return []

    def get_embedding_layer(self) -> nn.Module:
        # Create a simple embedding module for dummy
        class DummyEmbedding(nn.Module):
            def __init__(self, weight):
                super().__init__()
                self.weight = weight

        return DummyEmbedding(self._dummy_embeddings)

    def get_lm_head(self) -> Optional[nn.Module]:
        # Create a simple linear layer as LM head
        class DummyLMHead(nn.Module):
            def __init__(self, hidden_size, vocab_size):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(vocab_size, hidden_size))

            def forward(self, x):
                return torch.matmul(x, self.weight.T)

        return DummyLMHead(self._hidden_size, self._vocab_size)

    def get_hidden_size(self) -> int:
        return self._hidden_size

    def get_num_layers(self) -> int:
        return self._num_layers


# Registry mapping model types to their adapter classes
MODEL_ADAPTERS: Dict[ModelType, Type[ModelAdapter]] = {
    ModelType.LLAMA: LlamaModelAdapter,
    ModelType.OPT: OptModelAdapter,
    ModelType.GPT2: GPT2ModelAdapter,
    ModelType.BERT: BertModelAdapter,
    ModelType.DUMMY: DummyModelAdapter,
}


def create_model_adapter(model_type: ModelType,
                        model: Optional[nn.Module] = None,
                        **kwargs) -> ModelAdapter:
    """
    Factory function to create appropriate adapter based on model type.

    Args:
        model_type: The type of model to create an adapter for.
        model: The model instance (None for dummy models).
        **kwargs: Additional arguments for specific adapter types.

    Returns:
        A ModelAdapter instance for the specified model type.

    Raises:
        KeyError: If model_type is not in the registry.
        InvalidModelError: If the model is invalid for the adapter type.
    """
    adapter_class = MODEL_ADAPTERS[model_type]

    # Pass kwargs only to DummyModelAdapter
    if model_type == ModelType.DUMMY:
        return adapter_class(model, **kwargs)
    else:
        return adapter_class(model)


def detect_model_type(model_name: str) -> ModelType:
    """
    Attempt to detect model type from model name string.

    Args:
        model_name: The model name/path string.

    Returns:
        The detected ModelType.

    Raises:
        UnsupportedModelError: If model type cannot be detected.
    """
    model_name_lower = model_name.lower()

    if "llama" in model_name_lower:
        return ModelType.LLAMA
    elif "opt" in model_name_lower:
        return ModelType.OPT
    elif "gpt2" in model_name_lower or "gpt-2" in model_name_lower:
        return ModelType.GPT2
    elif "bert" in model_name_lower:
        return ModelType.BERT
    elif model_name_lower == "dummy":
        return ModelType.DUMMY
    else:
        raise UnsupportedModelError(
            f"Cannot detect model type from name: {model_name}. "
            f"Supported types: {', '.join(t.value for t in ModelType)}"
        )