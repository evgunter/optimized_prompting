"""
Activation management for prompt optimization.

This module handles the storage, manipulation, and state management
of activation tensors used in prompt optimization.
"""

from enum import Enum
from typing import Optional, List
import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict

from .exceptions import ActivationError, UninitializedError


class ActivationState(Enum):
    """States for activation tensors."""
    UNINITIALIZED = "uninitialized"
    INITIALIZED = "initialized"
    OPTIMIZED = "optimized"


class ActivationManagerConfig(BaseModel):
    """Serializable configuration for ActivationManager."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    hidden_size: int
    num_layers: int
    num_tokens: Optional[int] = None
    state: str
    device: str
    dtype: str


class ActivationManager:
    """
    Manages activation tensors and their state.

    This class is responsible for storing and managing the learnable
    activation tensors that represent optimized prompt embeddings.
    """

    def __init__(self, hidden_size: int, num_layers: int,
                 device: Optional[torch.device] = None,
                 dtype: torch.dtype = torch.float32):
        """
        Initialize the activation manager.

        Args:
            hidden_size: Hidden dimension size of the model.
            num_layers: Number of transformer layers.
            device: Device to store activations on.
            dtype: Data type for activations.
        """
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.device = device if device else torch.device("cpu")
        self.dtype = dtype

        self.state = ActivationState.UNINITIALIZED
        self.activations: Optional[nn.ParameterList] = None
        self.num_tokens: Optional[int] = None

    def initialize(self, num_tokens: int, init_std: float = 0.02) -> None:
        """
        Initialize activation tensors with random values.

        Args:
            num_tokens: Number of tokens in the prompt.
            init_std: Standard deviation for initialization.

        Raises:
            ActivationError: If already initialized.
        """
        if self.state != ActivationState.UNINITIALIZED:
            raise ActivationError(
                f"Cannot initialize activations in state {self.state}. "
                "Activations already initialized."
            )

        self.num_tokens = num_tokens

        # Create activation tensors for embeddings + each layer's output
        # Shape: [num_tokens, hidden_size]
        self.activations = nn.ParameterList([
            nn.Parameter(
                torch.randn(
                    num_tokens,
                    self.hidden_size,
                    device=self.device,
                    dtype=self.dtype,
                )
            )
            for _ in range(self.num_layers + 1)  # +1 for embeddings
        ])

        # Initialize with small random values
        for activation in self.activations:
            nn.init.normal_(activation, mean=0.0, std=init_std)

        self.state = ActivationState.INITIALIZED

    def initialize_from_tensors(self, tensors: List[torch.Tensor]) -> None:
        """
        Initialize activations from existing tensors.

        Args:
            tensors: List of activation tensors to copy.

        Raises:
            ActivationError: If tensors are invalid or already initialized.
        """
        if self.state != ActivationState.UNINITIALIZED:
            raise ActivationError(
                f"Cannot initialize activations in state {self.state}. "
                "Activations already initialized."
            )

        if not tensors:
            raise ActivationError("Cannot initialize from empty tensor list")

        # Validate tensor shapes
        expected_num_tensors = self.num_layers + 1
        if len(tensors) != expected_num_tensors:
            raise ActivationError(
                f"Expected {expected_num_tensors} tensors, got {len(tensors)}"
            )

        # Get num_tokens from first tensor
        self.num_tokens = tensors[0].shape[0]

        # Validate all tensors have correct shape
        for i, tensor in enumerate(tensors):
            if tensor.shape != (self.num_tokens, self.hidden_size):
                raise ActivationError(
                    f"Tensor {i} has shape {tensor.shape}, "
                    f"expected ({self.num_tokens}, {self.hidden_size})"
                )

        # Create parameter list from tensors
        self.activations = nn.ParameterList([
            nn.Parameter(tensor.to(device=self.device, dtype=self.dtype).clone())
            for tensor in tensors
        ])

        self.state = ActivationState.INITIALIZED

    def get_embeddings(self) -> torch.Tensor:
        """
        Get the embedding-level activations.

        Returns:
            The embedding activation tensor.

        Raises:
            UninitializedError: If activations are not initialized.
        """
        if self.state == ActivationState.UNINITIALIZED:
            raise UninitializedError(
                "Cannot get embeddings from uninitialized activations"
            )
        return self.activations[0]

    def get_layer_activation(self, layer_idx: int) -> torch.Tensor:
        """
        Get activations for a specific layer.

        Args:
            layer_idx: Index of the transformer layer (0-based).

        Returns:
            The activation tensor for the specified layer.

        Raises:
            UninitializedError: If activations are not initialized.
            ActivationError: If layer index is out of range.
        """
        if self.state == ActivationState.UNINITIALIZED:
            raise UninitializedError(
                "Cannot get layer activation from uninitialized activations"
            )

        # Add 1 to layer_idx because activations[0] is embeddings
        activation_idx = layer_idx + 1
        if activation_idx >= len(self.activations):
            raise ActivationError(
                f"Layer index {layer_idx} out of range. "
                f"Model has {self.num_layers} layers."
            )

        return self.activations[activation_idx]

    def get_all_activations(self) -> nn.ParameterList:
        """
        Get all activation tensors.

        Returns:
            The parameter list containing all activations.

        Raises:
            UninitializedError: If activations are not initialized.
        """
        if self.state == ActivationState.UNINITIALIZED:
            raise UninitializedError(
                "Cannot get activations from uninitialized manager"
            )
        return self.activations

    def mark_as_optimized(self) -> None:
        """Mark activations as having been optimized."""
        if self.state == ActivationState.UNINITIALIZED:
            raise UninitializedError(
                "Cannot mark uninitialized activations as optimized"
            )
        self.state = ActivationState.OPTIMIZED

    def clone(self) -> "ActivationManager":
        """
        Create a deep copy of this activation manager.

        Returns:
            A new ActivationManager with cloned activations.
        """
        new_manager = ActivationManager(
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            device=self.device,
            dtype=self.dtype,
        )

        if self.state != ActivationState.UNINITIALIZED:
            new_manager.num_tokens = self.num_tokens
            new_manager.activations = nn.ParameterList([
                nn.Parameter(activation.clone())
                for activation in self.activations
            ])
            new_manager.state = self.state

        return new_manager

    def serialize(self) -> dict:
        """
        Serialize activation manager to a dictionary.

        Returns:
            Dictionary containing the manager's state and activations.
        """
        config = ActivationManagerConfig(
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            num_tokens=self.num_tokens,
            state=self.state.value,
            device=str(self.device),
            dtype=str(self.dtype),
        )

        result = config.model_dump()

        if self.state != ActivationState.UNINITIALIZED:
            result["activations"] = [
                activation.detach().cpu()
                for activation in self.activations
            ]

        return result

    @classmethod
    def deserialize(cls, data: dict) -> "ActivationManager":
        """
        Deserialize activation manager from a dictionary.

        Args:
            data: Dictionary containing manager state and activations.

        Returns:
            ActivationManager instance.
        """
        # Validate config structure
        config = ActivationManagerConfig.model_validate(data)

        # Parse device and dtype
        device = torch.device(config.device)
        dtype_map = {
            "torch.float16": torch.float16,
            "torch.float32": torch.float32,
            "torch.float64": torch.float64,
            "torch.bfloat16": torch.bfloat16,
        }
        dtype = dtype_map.get(config.dtype, torch.float32)

        manager = cls(
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            device=device,
            dtype=dtype,
        )

        # Restore state
        state = ActivationState(config.state)
        if state != ActivationState.UNINITIALIZED:
            manager.initialize_from_tensors(data["activations"])
            manager.state = state

        return manager
