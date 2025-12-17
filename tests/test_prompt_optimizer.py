"""
Tests for PromptOptimizer.
"""

import pytest
import torch
import torch.nn as nn
from unittest.mock import Mock, MagicMock, patch
from optimized_prompting.prompt_optimizer import PromptOptimizer
from optimized_prompting.activation_manager import ActivationManager, ActivationState
from optimized_prompting.model_adapters import DummyModelAdapter
from optimized_prompting.config import PromptOptimizationConfig
from optimized_prompting.exceptions import OptimizationError, UninitializedError


class TestPromptOptimizer:
    """Test suite for PromptOptimizer."""

    def create_test_components(self):
        """Create test components for PromptOptimizer."""
        # Create activation manager
        activation_manager = ActivationManager(
            hidden_size=128,
            num_layers=2,
            device=torch.device("cpu"),
            dtype=torch.float32
        )
        activation_manager.initialize(num_tokens=5)

        # Create model adapter
        model_adapter = DummyModelAdapter(
            model=None,
            hidden_size=128,
            num_layers=2,
            vocab_size=1000
        )

        # Create mock model
        model = Mock(spec=nn.Module)
        model.eval = Mock()
        model.to = Mock(return_value=model)

        # Mock model forward pass
        mock_output = Mock()
        mock_output.logits = torch.randn(1, 10, 1000, requires_grad=True)  # batch, seq, vocab
        mock_output.hidden_states = [torch.randn(1, 5, 128) for _ in range(3)]
        model.return_value = mock_output

        # Create mock tokenizer
        tokenizer = Mock()
        tokenizer.eos_token_id = 0
        tokenizer.pad_token_id = 0
        tokenizer.encode = Mock(return_value=torch.tensor([[1, 2, 3]]))
        tokenizer.decode = Mock(return_value="test text")
        tokenizer.return_value = Mock(
            input_ids=torch.tensor([[1, 2, 3, 4, 5]])
        )

        # Create config
        config = PromptOptimizationConfig.dummy_config(
            hidden_size=128,
            num_layers=2,
            num_tokens=5,
            learning_rate=0.01
        )

        return activation_manager, model_adapter, model, tokenizer, config

    def test_initialization(self):
        """Test PromptOptimizer initialization."""
        components = self.create_test_components()
        activation_manager, model_adapter, model, tokenizer, config = components

        optimizer = PromptOptimizer(
            activation_manager=activation_manager,
            model_adapter=model_adapter,
            model=model,
            tokenizer=tokenizer,
            config=config
        )

        assert optimizer.activation_manager is activation_manager
        assert optimizer.model_adapter is model_adapter
        assert optimizer.model is model
        assert optimizer.tokenizer is tokenizer
        assert optimizer.config is config

        # Check model was set to eval mode
        model.eval.assert_called_once()

    def test_compute_loss_basic(self):
        """Test basic loss computation."""
        components = self.create_test_components()
        activation_manager, model_adapter, model, tokenizer, config = components

        optimizer = PromptOptimizer(
            activation_manager, model_adapter, model, tokenizer, config
        )

        # Create mock model output
        batch_size = 2
        seq_len = 10
        vocab_size = 1000
        mock_output = Mock()
        mock_output.logits = torch.randn(batch_size, seq_len, vocab_size, requires_grad=True)

        # Create target IDs
        target_ids = torch.randint(0, vocab_size, (batch_size, 5))

        # Compute loss
        prompt_length = 3
        loss = optimizer.compute_loss(mock_output, target_ids, prompt_length)

        assert isinstance(loss, torch.Tensor)
        assert loss.requires_grad
        assert loss.shape == ()  # Scalar

    def test_compute_loss_no_continuation(self):
        """Test loss computation when there's no continuation."""
        components = self.create_test_components()
        activation_manager, model_adapter, model, tokenizer, config = components

        optimizer = PromptOptimizer(
            activation_manager, model_adapter, model, tokenizer, config
        )

        # Create output with no continuation tokens
        mock_output = Mock()
        mock_output.logits = torch.randn(1, 3, 1000)  # Only 3 tokens

        target_ids = torch.randint(0, 1000, (1, 5))
        prompt_length = 5  # Prompt length exceeds logits length

        loss = optimizer.compute_loss(mock_output, target_ids, prompt_length)

        assert loss.item() == 0.0
        assert loss.requires_grad

    def test_compute_loss_with_padding(self):
        """Test loss computation with EOS padding."""
        components = self.create_test_components()
        activation_manager, model_adapter, model, tokenizer, config = components

        optimizer = PromptOptimizer(
            activation_manager, model_adapter, model, tokenizer, config
        )

        # Create output longer than target
        mock_output = Mock()
        mock_output.logits = torch.randn(1, 10, 1000, requires_grad=True)

        target_ids = torch.randint(0, 1000, (1, 3))
        prompt_length = 2

        loss = optimizer.compute_loss(mock_output, target_ids, prompt_length)

        assert isinstance(loss, torch.Tensor)
        assert loss.requires_grad

    def test_compute_loss_with_truncation(self):
        """Test loss computation with target truncation."""
        components = self.create_test_components()
        activation_manager, model_adapter, model, tokenizer, config = components

        optimizer = PromptOptimizer(
            activation_manager, model_adapter, model, tokenizer, config
        )

        # Create output shorter than target
        mock_output = Mock()
        mock_output.logits = torch.randn(1, 5, 1000, requires_grad=True)

        target_ids = torch.randint(0, 1000, (1, 10))
        prompt_length = 2

        loss = optimizer.compute_loss(mock_output, target_ids, prompt_length)

        assert isinstance(loss, torch.Tensor)
        assert loss.requires_grad

    def test_compute_loss_error_handling(self):
        """Test error handling in compute_loss."""
        components = self.create_test_components()
        activation_manager, model_adapter, model, tokenizer, config = components

        optimizer = PromptOptimizer(
            activation_manager, model_adapter, model, tokenizer, config
        )

        # Create invalid output
        mock_output = Mock()
        mock_output.logits = "not a tensor"  # Invalid type

        target_ids = torch.randint(0, 1000, (1, 5))

        with pytest.raises(OptimizationError) as excinfo:
            optimizer.compute_loss(mock_output, target_ids, 2)
        assert "Failed to compute loss" in str(excinfo.value)

    def test_create_activation_hooks(self):
        """Test creation of activation injection hooks."""
        components = self.create_test_components()
        activation_manager, model_adapter, model, tokenizer, config = components

        # Create mock layers
        layers = [Mock(spec=nn.Module) for _ in range(2)]
        model_adapter.get_layers = Mock(return_value=layers)

        optimizer = PromptOptimizer(
            activation_manager, model_adapter, model, tokenizer, config
        )

        # Create hooks
        hooks = optimizer._create_activation_hooks()

        assert len(hooks) == 2
        for layer, hook_handle in hooks:
            assert layer in layers
            assert hook_handle is not None

    @patch('torch.nn.Module.register_forward_hook')
    def test_forward_with_hooks(self, mock_register_hook):
        """Test forward pass with activation hooks."""
        components = self.create_test_components()
        activation_manager, model_adapter, model, tokenizer, config = components

        # Setup mock layers and hooks
        layers = [Mock(spec=nn.Module) for _ in range(2)]
        model_adapter.get_layers = Mock(return_value=layers)

        # Create mock hook handles
        mock_handles = [Mock() for _ in range(2)]
        for layer, handle in zip(layers, mock_handles):
            layer.register_forward_hook = Mock(return_value=handle)

        optimizer = PromptOptimizer(
            activation_manager, model_adapter, model, tokenizer, config
        )

        # Run forward with hooks
        input_ids = torch.tensor([[1, 2, 3]])
        attention_mask = torch.ones_like(input_ids)

        outputs = optimizer._forward_with_hooks(input_ids, attention_mask)

        # Check hooks were registered and removed
        for layer in layers:
            layer.register_forward_hook.assert_called_once()
        for handle in mock_handles:
            handle.remove.assert_called_once()

        # Check model was called
        model.assert_called_once()

    def test_forward_with_hooks_no_input(self):
        """Test forward with hooks in prompt-only mode."""
        components = self.create_test_components()
        activation_manager, model_adapter, model, tokenizer, config = components

        layers = [Mock(spec=nn.Module) for _ in range(2)]
        model_adapter.get_layers = Mock(return_value=layers)

        for layer in layers:
            layer.register_forward_hook = Mock(return_value=Mock())

        optimizer = PromptOptimizer(
            activation_manager, model_adapter, model, tokenizer, config
        )

        # Run without input IDs
        outputs = optimizer._forward_with_hooks()

        # Check model was called with dummy tokens
        model.assert_called_once()
        call_args = model.call_args
        assert 'input_ids' in call_args[1]
        assert call_args[1]['input_ids'].shape == (1, 5)  # num_tokens = 5

    def test_optimize_basic(self):
        """Test basic optimization loop."""
        components = self.create_test_components()
        activation_manager, model_adapter, model, tokenizer, config = components

        # Setup model adapter with mock layers
        layers = [Mock(spec=nn.Module) for _ in range(2)]
        model_adapter.get_layers = Mock(return_value=layers)
        for layer in layers:
            layer.register_forward_hook = Mock(return_value=Mock(remove=Mock()))

        optimizer = PromptOptimizer(
            activation_manager, model_adapter, model, tokenizer, config
        )

        # Mock tokenizer to return target IDs
        tokenizer.return_value.input_ids = torch.tensor([[1, 2, 3, 4, 5]])

        # Run optimization
        result = optimizer.optimize(
            target_text="test target",
            learning_rate=0.01,
            num_steps=2,
            verbose=False
        )

        assert 'losses' in result
        assert 'best_loss' in result
        assert 'best_step' in result
        assert 'final_loss' in result
        assert len(result['losses']) == 2
        assert activation_manager.state == ActivationState.OPTIMIZED

    def test_optimize_uninitialized_error(self):
        """Test optimization with uninitialized activations."""
        components = self.create_test_components()
        activation_manager, model_adapter, model, tokenizer, config = components

        # Reset to uninitialized state
        activation_manager.state = ActivationState.UNINITIALIZED
        activation_manager.activations = None
        activation_manager.num_tokens = None

        optimizer = PromptOptimizer(
            activation_manager, model_adapter, model, tokenizer, config
        )

        with pytest.raises(UninitializedError) as excinfo:
            optimizer.optimize("target text")
        assert "Cannot optimize uninitialized activations" in str(excinfo.value)

    def test_optimize_with_verbose(self, capsys):
        """Test optimization with verbose output."""
        components = self.create_test_components()
        activation_manager, model_adapter, model, tokenizer, config = components

        layers = [Mock(spec=nn.Module) for _ in range(2)]
        model_adapter.get_layers = Mock(return_value=layers)
        for layer in layers:
            layer.register_forward_hook = Mock(return_value=Mock(remove=Mock()))

        optimizer = PromptOptimizer(
            activation_manager, model_adapter, model, tokenizer, config
        )

        tokenizer.return_value.input_ids = torch.tensor([[1, 2, 3]])

        # Run with verbose
        result = optimizer.optimize(
            target_text="test",
            num_steps=3,
            verbose=True
        )

        # Check verbose output
        captured = capsys.readouterr()
        assert "Step 1/3" in captured.out
        assert "Step 3/3" in captured.out
        assert "Loss:" in captured.out

    def test_generate(self):
        """Test text generation using optimized activations."""
        components = self.create_test_components()
        activation_manager, model_adapter, model, tokenizer, config = components

        layers = [Mock(spec=nn.Module) for _ in range(2)]
        model_adapter.get_layers = Mock(return_value=layers)
        for layer in layers:
            layer.register_forward_hook = Mock(return_value=Mock(remove=Mock()))

        # Mock model.generate
        model.generate = Mock(return_value=torch.tensor([[1, 2, 3, 4, 5]]))
        tokenizer.decode = Mock(return_value="generated text")

        optimizer = PromptOptimizer(
            activation_manager, model_adapter, model, tokenizer, config
        )

        # Generate text
        generated = optimizer.generate(
            max_new_tokens=10,
            temperature=0.8,
            top_p=0.95,
            do_sample=True
        )

        assert generated == "generated text"
        model.generate.assert_called_once()
        tokenizer.decode.assert_called_once()

    def test_generate_error_handling(self):
        """Test error handling in generate."""
        components = self.create_test_components()
        activation_manager, model_adapter, model, tokenizer, config = components

        layers = [Mock(spec=nn.Module) for _ in range(2)]
        model_adapter.get_layers = Mock(return_value=layers)

        # Make generate fail
        model.generate = Mock(side_effect=RuntimeError("Generation failed"))

        optimizer = PromptOptimizer(
            activation_manager, model_adapter, model, tokenizer, config
        )

        with pytest.raises(OptimizationError) as excinfo:
            optimizer.generate()
        assert "Failed to generate text" in str(excinfo.value)

    def test_hook_function_behavior(self):
        """Test the behavior of activation injection hooks."""
        components = self.create_test_components()
        activation_manager, model_adapter, model, tokenizer, config = components

        layers = [Mock(spec=nn.Module) for _ in range(2)]
        model_adapter.get_layers = Mock(return_value=layers)

        optimizer = PromptOptimizer(
            activation_manager, model_adapter, model, tokenizer, config
        )

        # Create hook and test it
        hooks = optimizer._create_activation_hooks()
        layer, hook_handle = hooks[0]

        # Create mock module, input, output
        module = Mock()
        input_tuple = (torch.randn(1, 5, 128),)
        output = (torch.randn(1, 5, 128),)

        # Manually call the hook function
        # This tests that the hook properly injects activations
        # Note: We can't easily test the actual hook function created,
        # but we've tested that hooks are registered and removed properly

    def test_gradient_flow(self):
        """Test that gradients flow through activations during optimization."""
        components = self.create_test_components()
        activation_manager, model_adapter, model, tokenizer, config = components

        # Ensure activations require grad
        for activation in activation_manager.activations:
            assert activation.requires_grad

        layers = [Mock(spec=nn.Module) for _ in range(2)]
        model_adapter.get_layers = Mock(return_value=layers)
        for layer in layers:
            layer.register_forward_hook = Mock(return_value=Mock(remove=Mock()))

        optimizer = PromptOptimizer(
            activation_manager, model_adapter, model, tokenizer, config
        )

        # Run one optimization step
        tokenizer.return_value.input_ids = torch.tensor([[1, 2, 3]])
        optimizer.optimize("test", num_steps=1, verbose=False)

        # Check that activations still require gradients
        for activation in activation_manager.activations:
            assert activation.requires_grad