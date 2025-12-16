"""
Configuration classes for optimized prompting.

This module provides configuration dataclasses for managing
initialization parameters and settings.
"""

from dataclasses import dataclass, field
from typing import Optional
import torch
from transformers import AutoConfig

from .model_adapters import ModelType, detect_model_type


@dataclass
class PromptOptimizationConfig:
    """
    Configuration for prompt optimization.

    This class encapsulates all the parameters needed to initialize
    and configure the prompt optimization system.
    """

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

    def __post_init__(self):
        """Validate and auto-populate configuration after initialization."""
        # Auto-detect device if not specified
        if self.device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Auto-detect model type if not specified
        if self.model_type is None:
            self.model_type = detect_model_type(self.model_name)

        # For real models, auto-detect hidden_size and num_layers if not specified
        if self.model_type != ModelType.DUMMY:
            if self.hidden_size is None or self.num_layers is None:
                try:
                    config = AutoConfig.from_pretrained(self.model_name)
                    if self.hidden_size is None:
                        self.hidden_size = config.hidden_size
                    if self.num_layers is None:
                        # Handle different config attribute names
                        if hasattr(config, "num_hidden_layers"):
                            self.num_layers = config.num_hidden_layers
                        elif hasattr(config, "n_layer"):
                            self.num_layers = config.n_layer
                        else:
                            raise ValueError(
                                f"Cannot determine number of layers from config for {self.model_name}"
                            )
                except Exception as e:
                    raise ValueError(
                        f"Failed to auto-detect model configuration for {self.model_name}: {e}"
                    )
        else:
            # For dummy models, use defaults if not specified
            if self.hidden_size is None:
                self.hidden_size = 128
            if self.num_layers is None:
                self.num_layers = 4

    @classmethod
    def from_model_name(cls, model_name: str, **kwargs) -> "PromptOptimizationConfig":
        """
        Factory method to create config from model name.

        Args:
            model_name: Name or path of the model.
            **kwargs: Additional configuration parameters.

        Returns:
            PromptOptimizationConfig instance.
        """
        return cls(model_name=model_name, **kwargs)

    @classmethod
    def dummy_config(cls, **kwargs) -> "PromptOptimizationConfig":
        """
        Factory method to create a dummy configuration for testing.

        Args:
            **kwargs: Optional configuration overrides.

        Returns:
            PromptOptimizationConfig instance configured for dummy model.
        """
        defaults = {
            "model_name": "dummy",
            "model_type": ModelType.DUMMY,
            "hidden_size": 128,
            "num_layers": 4,
            "dtype": torch.float32,
        }
        defaults.update(kwargs)
        return cls(**defaults)

    def to_dict(self) -> dict:
        """
        Convert configuration to dictionary.

        Returns:
            Dictionary representation of the configuration.
        """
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
    def from_dict(cls, config_dict: dict) -> "PromptOptimizationConfig":
        """
        Create configuration from dictionary.

        Args:
            config_dict: Dictionary with configuration parameters.

        Returns:
            PromptOptimizationConfig instance.
        """
        # Handle special conversions
        if "model_type" in config_dict and config_dict["model_type"]:
            config_dict["model_type"] = ModelType(config_dict["model_type"])

        if "device" in config_dict and config_dict["device"]:
            config_dict["device"] = torch.device(config_dict["device"])

        if "dtype" in config_dict:
            dtype_str = config_dict["dtype"]
            if dtype_str == "torch.float16":
                config_dict["dtype"] = torch.float16
            elif dtype_str == "torch.float32":
                config_dict["dtype"] = torch.float32
            elif dtype_str == "torch.float64":
                config_dict["dtype"] = torch.float64
            # Add more dtype conversions as needed

        return cls(**config_dict)