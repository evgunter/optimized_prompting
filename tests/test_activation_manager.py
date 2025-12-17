"""
Tests for the ActivationManager class.
"""

import pytest
import torch
import torch.nn as nn
from optimized_prompting.activation_manager import (
    ActivationManager,
    ActivationState,
    ActivationManagerConfig,
)
from optimized_prompting.exceptions import ActivationError, UninitializedError


class TestActivationManager:
    """Test suite for ActivationManager."""

    def test_initialization(self):
        """Test basic initialization of ActivationManager."""
        manager = ActivationManager(
            hidden_size=768,
            num_layers=12,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

        assert manager.hidden_size == 768
        assert manager.num_layers == 12
        assert manager.device == torch.device("cpu")
        assert manager.dtype == torch.float32
        assert manager.state == ActivationState.UNINITIALIZED
        assert manager.activations is None
        assert manager.num_tokens is None

    def test_initialize_random(self):
        """Test random initialization of activations."""
        manager = ActivationManager(hidden_size=256, num_layers=4)
        manager.initialize(num_tokens=10, init_std=0.02)

        assert manager.state == ActivationState.INITIALIZED
        assert manager.num_tokens == 10
        assert len(manager.activations) == 5  # num_layers + 1 for embeddings

        # Check shape of each activation
        for activation in manager.activations:
            assert activation.shape == (10, 256)
            assert isinstance(activation, nn.Parameter)
            assert activation.requires_grad

    def test_initialize_twice_raises_error(self):
        """Test that initializing twice raises an error."""
        manager = ActivationManager(hidden_size=256, num_layers=4)
        manager.initialize(num_tokens=10)

        with pytest.raises(ActivationError) as excinfo:
            manager.initialize(num_tokens=10)
        assert "Cannot initialize activations in state" in str(excinfo.value)

    def test_initialize_from_tensors(self):
        """Test initialization from existing tensors."""
        hidden_size = 128
        num_layers = 3
        num_tokens = 5

        # Create test tensors
        tensors = [
            torch.randn(num_tokens, hidden_size)
            for _ in range(num_layers + 1)
        ]

        manager = ActivationManager(
            hidden_size=hidden_size,
            num_layers=num_layers
        )
        manager.initialize_from_tensors(tensors)

        assert manager.state == ActivationState.INITIALIZED
        assert manager.num_tokens == num_tokens
        assert len(manager.activations) == num_layers + 1

        # Check that tensors were copied (not same object)
        for original, loaded in zip(tensors, manager.activations):
            assert torch.allclose(original, loaded)
            assert original is not loaded.data

    def test_initialize_from_invalid_tensors(self):
        """Test initialization with invalid tensors raises errors."""
        manager = ActivationManager(hidden_size=128, num_layers=3)

        # Empty tensor list
        with pytest.raises(ActivationError) as excinfo:
            manager.initialize_from_tensors([])
        assert "Cannot initialize from empty tensor list" in str(excinfo.value)

        # Wrong number of tensors
        tensors = [torch.randn(5, 128) for _ in range(2)]  # Should be 4
        with pytest.raises(ActivationError) as excinfo:
            manager.initialize_from_tensors(tensors)
        assert "Expected 4 tensors, got 2" in str(excinfo.value)

        # Wrong tensor shape
        tensors = [torch.randn(5, 64) for _ in range(4)]  # Wrong hidden size
        with pytest.raises(ActivationError) as excinfo:
            manager.initialize_from_tensors(tensors)
        assert "has shape" in str(excinfo.value)

    def test_get_embeddings(self):
        """Test getting embedding-level activations."""
        manager = ActivationManager(hidden_size=256, num_layers=4)

        # Should raise when uninitialized
        with pytest.raises(UninitializedError):
            manager.get_embeddings()

        # Initialize and test
        manager.initialize(num_tokens=10)
        embeddings = manager.get_embeddings()
        assert embeddings.shape == (10, 256)
        assert embeddings is manager.activations[0]

    def test_get_layer_activation(self):
        """Test getting activations for specific layers."""
        manager = ActivationManager(hidden_size=256, num_layers=4)
        manager.initialize(num_tokens=10)

        # Test getting each layer
        for layer_idx in range(4):
            activation = manager.get_layer_activation(layer_idx)
            assert activation.shape == (10, 256)
            # Layer 0 should correspond to activations[1] (after embeddings)
            assert activation is manager.activations[layer_idx + 1]

        # Test out of range
        with pytest.raises(ActivationError) as excinfo:
            manager.get_layer_activation(4)
        assert "Layer index 4 out of range" in str(excinfo.value)

    def test_get_layer_activation_uninitialized(self):
        """Test getting layer activation when uninitialized raises error."""
        manager = ActivationManager(hidden_size=256, num_layers=4)

        with pytest.raises(UninitializedError):
            manager.get_layer_activation(0)

    def test_get_all_activations(self):
        """Test getting all activation tensors."""
        manager = ActivationManager(hidden_size=256, num_layers=4)

        # Should raise when uninitialized
        with pytest.raises(UninitializedError):
            manager.get_all_activations()

        # Initialize and test
        manager.initialize(num_tokens=10)
        all_activations = manager.get_all_activations()
        assert isinstance(all_activations, nn.ParameterList)
        assert len(all_activations) == 5
        assert all_activations is manager.activations

    def test_mark_as_optimized(self):
        """Test marking activations as optimized."""
        manager = ActivationManager(hidden_size=256, num_layers=4)

        # Should raise when uninitialized
        with pytest.raises(UninitializedError):
            manager.mark_as_optimized()

        # Initialize and mark as optimized
        manager.initialize(num_tokens=10)
        assert manager.state == ActivationState.INITIALIZED

        manager.mark_as_optimized()
        assert manager.state == ActivationState.OPTIMIZED

    def test_clone(self):
        """Test cloning an activation manager."""
        original = ActivationManager(
            hidden_size=256,
            num_layers=4,
            device=torch.device("cpu"),
            dtype=torch.float16
        )
        original.initialize(num_tokens=10)
        original.mark_as_optimized()

        # Modify one activation to test deep copy
        with torch.no_grad():
            original.activations[0] += 1.0

        # Clone
        cloned = original.clone()

        # Check properties are copied
        assert cloned.hidden_size == original.hidden_size
        assert cloned.num_layers == original.num_layers
        assert cloned.device == original.device
        assert cloned.dtype == original.dtype
        assert cloned.num_tokens == original.num_tokens
        assert cloned.state == original.state

        # Check activations are deep copied
        assert len(cloned.activations) == len(original.activations)
        for orig_act, clone_act in zip(original.activations, cloned.activations):
            assert torch.allclose(orig_act, clone_act)
            assert orig_act is not clone_act  # Different objects

        # Modify cloned activations and verify original unchanged
        with torch.no_grad():
            cloned.activations[0] += 1.0
        assert not torch.allclose(original.activations[0], cloned.activations[0])

    def test_clone_uninitialized(self):
        """Test cloning an uninitialized manager."""
        original = ActivationManager(hidden_size=256, num_layers=4)
        cloned = original.clone()

        assert cloned.state == ActivationState.UNINITIALIZED
        assert cloned.activations is None
        assert cloned.num_tokens is None

    def test_serialize_and_deserialize(self):
        """Test serialization and deserialization."""
        # Create and initialize manager
        original = ActivationManager(
            hidden_size=256,
            num_layers=4,
            device=torch.device("cpu"),
            dtype=torch.float32
        )
        original.initialize(num_tokens=10)
        original.mark_as_optimized()

        # Serialize
        serialized = original.serialize()

        # Check serialized format
        assert "hidden_size" in serialized
        assert "num_layers" in serialized
        assert "num_tokens" in serialized
        assert "state" in serialized
        assert "device" in serialized
        assert "dtype" in serialized
        assert "activations" in serialized

        assert serialized["state"] == "optimized"
        assert len(serialized["activations"]) == 5

        # Deserialize
        restored = ActivationManager.deserialize(serialized)

        # Check restored properties
        assert restored.hidden_size == original.hidden_size
        assert restored.num_layers == original.num_layers
        assert restored.num_tokens == original.num_tokens
        assert restored.state == original.state
        assert str(restored.device) == str(original.device)

        # Check activations match
        for orig_act, rest_act in zip(original.activations, restored.activations):
            assert torch.allclose(orig_act, rest_act)

    def test_serialize_uninitialized(self):
        """Test serialization of uninitialized manager."""
        manager = ActivationManager(hidden_size=256, num_layers=4)
        serialized = manager.serialize()

        assert serialized["state"] == "uninitialized"
        assert "activations" not in serialized

        # Deserialize and check
        restored = ActivationManager.deserialize(serialized)
        assert restored.state == ActivationState.UNINITIALIZED
        assert restored.activations is None

    def test_device_placement(self):
        """Test that activations are placed on correct device."""
        if torch.cuda.is_available():
            cuda_device = torch.device("cuda:0")
            manager = ActivationManager(
                hidden_size=128,
                num_layers=2,
                device=cuda_device
            )
            manager.initialize(num_tokens=5)

            for activation in manager.activations:
                assert activation.device.type == "cuda"
                assert activation.device.index == 0
        else:
            # Test CPU device
            manager = ActivationManager(
                hidden_size=128,
                num_layers=2,
                device=torch.device("cpu")
            )
            manager.initialize(num_tokens=5)

            for activation in manager.activations:
                assert activation.device.type == "cpu"

    def test_dtype_consistency(self):
        """Test that activations use the correct dtype."""
        dtypes_to_test = [torch.float16, torch.float32, torch.bfloat16]

        for dtype in dtypes_to_test:
            if dtype == torch.bfloat16 and not torch.cuda.is_available():
                continue  # bfloat16 may not be available on CPU

            manager = ActivationManager(
                hidden_size=128,
                num_layers=2,
                dtype=dtype
            )
            manager.initialize(num_tokens=5)

            for activation in manager.activations:
                assert activation.dtype == dtype

    def test_config_validation(self):
        """Test ActivationManagerConfig validation."""
        # Valid config
        config = ActivationManagerConfig(
            hidden_size=256,
            num_layers=4,
            num_tokens=10,
            state="initialized",
            device="cpu",
            dtype="torch.float32"
        )
        assert config.hidden_size == 256

        # Test model_dump
        dumped = config.model_dump()
        assert dumped["hidden_size"] == 256
        assert dumped["state"] == "initialized"

    def test_gradients_enabled(self):
        """Test that activations have gradients enabled for optimization."""
        manager = ActivationManager(hidden_size=128, num_layers=2)
        manager.initialize(num_tokens=5)

        # All activations should require gradients
        for activation in manager.activations:
            assert activation.requires_grad

        # Test that gradients can be computed
        loss = sum(activation.sum() for activation in manager.activations)
        loss.backward()

        # Check gradients exist
        for activation in manager.activations:
            assert activation.grad is not None
            assert activation.grad.shape == activation.shape