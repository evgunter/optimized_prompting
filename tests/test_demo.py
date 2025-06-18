#!/usr/bin/env python3
"""
Unit tests for demo.py functions that don't require a real model.
"""

import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from optimized_prompting import OptimizablePromptActivations
from optimized_prompting.demo import (
    create_argument_parser,
    save_and_load_activations,
    compare_activations,
    simulate_dummy_optimization,
    save_loss_plot,
    demonstrate_argmax_decoding,
)


class TestDemoFunctions(unittest.TestCase):
    """Test suite for demo.py functions."""

    def setUp(self):
        """Set up test fixtures."""
        self.device = torch.device("cpu")
        self.temp_dir = tempfile.mkdtemp()
        
    def tearDown(self):
        """Clean up test fixtures."""
        # Clean up temporary directory
        import shutil
        shutil.rmtree(self.temp_dir)

    def test_create_argument_parser(self):
        """Test argument parser creation."""
        parser = create_argument_parser()
        
        # Test parsing with dummy arguments
        args = parser.parse_args(["--use-dummy", "--verbose"])
        self.assertTrue(args.use_dummy)
        self.assertTrue(args.verbose)
        self.assertFalse(args.use_real_model)
        self.assertEqual(args.target_text, "Golden Gate Bridge")
        self.assertEqual(args.learning_rate, 0.01)
        self.assertEqual(args.num_steps, 10)
        
        # Test parsing with custom arguments
        args = parser.parse_args([
            "--use-real-model",
            "--target-text", "Eiffel Tower",
            "--learning-rate", "0.05",
            "--num-steps", "20"
        ])
        self.assertTrue(args.use_real_model)
        self.assertFalse(args.use_dummy)
        self.assertEqual(args.target_text, "Eiffel Tower")
        self.assertEqual(args.learning_rate, 0.05)
        self.assertEqual(args.num_steps, 20)

    def test_save_and_load_activations(self):
        """Test saving activations to file."""
        # Create dummy activations
        activations = OptimizablePromptActivations(
            hidden_size=64, num_layers=2, num_tokens=10, device=self.device
        )
        
        # Save activations
        save_path = save_and_load_activations(activations, self.temp_dir)
        
        # Check that file was created
        self.assertTrue(os.path.exists(save_path))
        self.assertEqual(save_path, os.path.join(self.temp_dir, "demo_activations.pt"))
        
        # Verify we can load the saved activations
        loaded_activations = OptimizablePromptActivations.load(save_path, device=self.device)
        self.assertEqual(len(loaded_activations.activations), len(activations.activations))
        self.assertEqual(loaded_activations.activations[0].shape, activations.activations[0].shape)

    def test_compare_activations(self):
        """Test comparing original and optimized activations."""
        # Create two sets of activations
        original = OptimizablePromptActivations(
            hidden_size=64, num_layers=2, num_tokens=10, device=self.device
        )
        optimized = original.clone()
        
        # Add some noise to optimized activations
        with torch.no_grad():
            for activation in optimized.activations:
                activation += torch.randn_like(activation) * 0.1
        
        # Capture printed output
        import io
        from contextlib import redirect_stdout
        
        f = io.StringIO()
        with redirect_stdout(f):
            compare_activations(original, optimized)
        
        output = f.getvalue()
        
        # Check that output contains layer differences
        self.assertIn("Layer 0 mean absolute difference:", output)
        self.assertIn("Layer 1 mean absolute difference:", output)
        
        # Verify differences are non-zero
        for line in output.strip().split('\n'):
            if "mean absolute difference:" in line:
                diff_value = float(line.split(": ")[1])
                self.assertGreater(diff_value, 0.0)

    def test_simulate_dummy_optimization(self):
        """Test dummy optimization simulation."""
        # Create activations
        activations = OptimizablePromptActivations(
            hidden_size=64, num_layers=2, num_tokens=10, device=self.device
        )
        
        # Store original values
        original_values = [act.clone() for act in activations.activations]
        
        # Run dummy optimization
        simulate_dummy_optimization(activations)
        
        # Check that activations were modified
        for i, (original, modified) in enumerate(zip(original_values, activations.activations)):
            diff = torch.mean(torch.abs(modified - original)).item()
            self.assertGreater(diff, 0.0, f"Layer {i} was not modified")
            self.assertLess(diff, 0.02, f"Layer {i} was modified too much")  # Should be small changes

    def test_save_loss_plot_without_matplotlib(self):
        """Test loss plot saving when matplotlib is not available."""
        losses = [10.0, 8.5, 7.2, 6.1, 5.5, 5.2, 5.0, 4.9, 4.8, 4.7]
        
        # Mock matplotlib import to raise ImportError
        with patch.dict(sys.modules, {'matplotlib.pyplot': None}):
            # Capture printed output
            import io
            from contextlib import redirect_stdout
            
            f = io.StringIO()
            with redirect_stdout(f):
                save_loss_plot(losses, "Test Target", self.temp_dir)
            
            output = f.getvalue()
            self.assertIn("Matplotlib not available", output)

    def test_save_loss_plot_with_matplotlib(self):
        """Test loss plot saving when matplotlib is available."""
        losses = [10.0, 8.5, 7.2, 6.1, 5.5, 5.2, 5.0, 4.9, 4.8, 4.7]
        
        try:
            import matplotlib.pyplot as plt
            # matplotlib is available, test normal operation
            save_loss_plot(losses, "Test Target", self.temp_dir)
            
            # Check that plot file was created
            plot_path = os.path.join(self.temp_dir, "optimization_loss.png")
            self.assertTrue(os.path.exists(plot_path))
        except ImportError:
            # Skip this test if matplotlib is not installed
            self.skipTest("matplotlib not available")

    def test_demonstrate_argmax_decoding_dummy(self):
        """Test argmax decoding demonstration for dummy model."""
        activations = OptimizablePromptActivations(
            hidden_size=64, num_layers=2, num_tokens=10, device=self.device
        )
        
        # Capture printed output
        import io
        from contextlib import redirect_stdout
        
        f = io.StringIO()
        with redirect_stdout(f):
            demonstrate_argmax_decoding(
                activations, 
                use_real_model=False,
                model_name="dummy",
                device=self.device,
                prompt_text="Test prompt"
            )
        
        output = f.getvalue()
        
        # Check expected output for dummy model
        self.assertIn("Demonstrating argmax decoding", output)
        self.assertIn("Using dummy model", output)
        self.assertIn("argmax decoder takes the most likely token", output)

    def test_activations_clone(self):
        """Test that cloning activations creates independent copies."""
        original = OptimizablePromptActivations(
            hidden_size=64, num_layers=2, num_tokens=10, device=self.device
        )
        
        # Clone the activations
        cloned = original.clone()
        
        # Modify the cloned activations
        with torch.no_grad():
            for activation in cloned.activations:
                activation += 1.0
        
        # Check that original activations were not modified
        for orig_act, clone_act in zip(original.activations, cloned.activations):
            self.assertFalse(torch.allclose(orig_act, clone_act))
            self.assertTrue(torch.allclose(clone_act - orig_act, torch.ones_like(orig_act)))

    def test_activation_shapes(self):
        """Test that activations have expected shapes."""
        hidden_size = 128
        num_layers = 4
        num_tokens = 20
        
        activations = OptimizablePromptActivations(
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_tokens=num_tokens,
            device=self.device
        )
        
        # Check number of layers
        self.assertEqual(len(activations.activations), num_layers)
        
        # Check shape of each layer
        for i, activation in enumerate(activations.activations):
            expected_shape = (num_tokens, hidden_size)
            self.assertEqual(
                activation.shape, 
                expected_shape,
                f"Layer {i} has unexpected shape: {activation.shape} != {expected_shape}"
            )

    def test_device_placement(self):
        """Test that activations are placed on correct device."""
        # Test CPU device
        cpu_activations = OptimizablePromptActivations(
            hidden_size=64, num_layers=2, num_tokens=10, device=torch.device("cpu")
        )
        
        for activation in cpu_activations.activations:
            self.assertEqual(activation.device.type, "cpu")
        
        # Test CUDA device if available
        if torch.cuda.is_available():
            cuda_device = torch.device("cuda")
            cuda_activations = OptimizablePromptActivations(
                hidden_size=64, num_layers=2, num_tokens=10, device=cuda_device
            )
            
            for activation in cuda_activations.activations:
                self.assertEqual(activation.device.type, "cuda")


if __name__ == "__main__":
    unittest.main()