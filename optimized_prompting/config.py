"""
Configuration classes for optimized prompting.

This module provides Pydantic models for managing initialization
parameters and settings with automatic validation and serialization.
"""

from typing import Optional, Any
import torch
from pydantic import BaseModel, field_validator, model_validator, ConfigDict
from transformers import AutoConfig

from .model_adapters import ModelType, detect_model_type


class TorchDeviceType:
    """Custom type for torch.device serialization."""
    pass


class TorchDtypeType:
    """Custom type for torch.dtype serialization."""
    pass


class PromptOptimizationConfig(BaseModel):
    """Configuration for prompt optimization."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_name: str
    model_type: Optional[ModelType] = None
    hidden_size: Optional[int] = None
    num_layers: Optional[int] = None
    device: Optional[torch.device] = None
    dtype: torch.dtype = torch.float32
    seed_prompt: Optional[str] = None
    num_tokens: Optional[int] = None
    learning_rate: float = 0.01
    vocab_size: int = 1000  # For dummy models

    @model_validator(mode="after")
    def auto_populate_fields(self) -> "PromptOptimizationConfig":
        """Auto-populate device, model_type, hidden_size, and num_layers."""
        # Auto-detect device if not specified
        if self.device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Auto-detect model type if not specified
        if self.model_type is None:
            self.model_type = detect_model_type(self.model_name)

        # For real models, auto-detect hidden_size and num_layers if not specified
        if self.model_type != ModelType.DUMMY:
            if self.hidden_size is None or self.num_layers is None:
                config = AutoConfig.from_pretrained(self.model_name)
                if self.hidden_size is None:
                    self.hidden_size = config.hidden_size
                if self.num_layers is None:
                    if hasattr(config, "num_hidden_layers"):
                        self.num_layers = config.num_hidden_layers
                    elif hasattr(config, "n_layer"):
                        self.num_layers = config.n_layer
                    else:
                        raise ValueError(
                            f"Cannot determine number of layers from config for {self.model_name}"
                        )
        else:
            # For dummy models, use defaults if not specified
            if self.hidden_size is None:
                self.hidden_size = 128
            if self.num_layers is None:
                self.num_layers = 4

        return self

    @classmethod
    def from_model_name(cls, model_name: str, **kwargs) -> "PromptOptimizationConfig":
        """Factory method to create config from model name."""
        return cls(model_name=model_name, **kwargs)

    @classmethod
    def dummy_config(cls, **kwargs) -> "PromptOptimizationConfig":
        """Factory method to create a dummy configuration for testing."""
        defaults = {
            "model_name": "dummy",
            "model_type": ModelType.DUMMY,
            "hidden_size": 128,
            "num_layers": 4,
            "dtype": torch.float32,
        }
        defaults.update(kwargs)
        return cls(**defaults)

    def serialize(self) -> dict:
        """Serialize config to a dictionary suitable for saving."""
        return {
            "model_name": self.model_name,
            "model_type": self.model_type.value if self.model_type else None,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "device": str(self.device) if self.device else None,
            "dtype": str(self.dtype),
            "seed_prompt": self.seed_prompt,
            "num_tokens": self.num_tokens,
            "learning_rate": self.learning_rate,
            "vocab_size": self.vocab_size,
        }

    @classmethod
    def deserialize(cls, data: dict) -> "PromptOptimizationConfig":
        """Deserialize config from a dictionary."""
        # Convert string representations back to proper types
        if "model_type" in data and data["model_type"]:
            data["model_type"] = ModelType(data["model_type"])

        if "device" in data and data["device"]:
            data["device"] = torch.device(data["device"])

        if "dtype" in data and isinstance(data["dtype"], str):
            dtype_map = {
                "torch.float16": torch.float16,
                "torch.float32": torch.float32,
                "torch.float64": torch.float64,
                "torch.bfloat16": torch.bfloat16,
            }
            data["dtype"] = dtype_map.get(data["dtype"], torch.float32)

        return cls(**data)
