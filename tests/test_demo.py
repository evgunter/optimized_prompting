#!/usr/bin/env python3
"""
Unit tests for demo.py functions that don't require a real model.
"""

import os
import tempfile
import shutil
from unittest.mock import patch
import sys

# TODO: what's up with this?
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch
from optimized_prompting import OptimizablePromptEmbeddings
from optimized_prompting.demo import (
    USE_MATPLOTLIB,
    create_argument_parser,
    save_and_load_activations,
    compare_activations,
    simulate_dummy_optimization,
    save_loss_plot,
    argmax_decode_activations,
)

# set to True to not require tests which load models to pass
OFFLINE = False


def skip_if_offline(e):
    if OFFLINE:
        pytest.skip(f"Test failed, possibly because of no internet: {e}")
    else:
        raise e


@pytest.fixture
def device():
    """Provide torch device for tests."""
    return torch.device("cpu")


@pytest.fixture
def temp_dir():
    """Provide temporary directory for tests."""
    temp_path = tempfile.mkdtemp()
    yield temp_path
    # Cleanup after test
    shutil.rmtree(temp_path)


def test_create_argument_parser():
    """Test argument parser creation."""
    parser = create_argument_parser()

    # Test parsing with dummy arguments
    args = parser.parse_args(["--use-dummy", "--verbose"])
    assert args.use_dummy is True
    assert args.verbose is True
    assert args.use_real_model is False
    assert args.target_text == "Golden Gate Bridge"
    assert args.learning_rate == 0.01
    assert args.num_steps == 10

    # Test parsing with custom arguments
    args = parser.parse_args(
        [
            "--use-real-model",
            "--target-text",
            "Eiffel Tower",
            "--learning-rate",
            "0.05",
            "--num-steps",
            "20",
        ]
    )
    assert args.use_real_model is True
    assert args.use_dummy is False
    assert args.target_text == "Eiffel Tower"
    assert args.learning_rate == 0.05
    assert args.num_steps == 20


def test_save_and_load_activations(device, temp_dir):
    """Test saving activations to file."""
    # Create dummy activations
    activations = OptimizablePromptEmbeddings(
        hidden_size=64, num_layers=2, num_tokens=10, device=device
    )

    # Save activations
    save_path = save_and_load_activations(activations, temp_dir)

    # Check that file was created
    assert os.path.exists(save_path)
    assert save_path == os.path.join(temp_dir, "demo_activations.pt")

    # Verify we can load the saved activations
    loaded_activations = OptimizablePromptEmbeddings.load(save_path, device=device)
    assert len(loaded_activations.activations) == len(activations.activations)
    assert loaded_activations.activations[0].shape == activations.activations[0].shape


def test_compare_activations(device, capsys):
    """Test comparing original and optimized activations."""
    # Create two sets of activations
    original = OptimizablePromptEmbeddings(
        hidden_size=64, num_layers=2, num_tokens=10, device=device
    )
    optimized = original.clone()

    # Add some noise to optimized activations
    with torch.no_grad():
        for activation in optimized.activations:
            activation += torch.randn_like(activation) * 0.1

    # Call the function
    compare_activations(original, optimized)

    # Capture printed output
    captured = capsys.readouterr()
    output = captured.out

    # Check that output contains layer differences
    assert "Layer 0 mean absolute difference:" in output
    assert "Layer 1 mean absolute difference:" in output

    # Verify differences are non-zero
    for line in output.strip().split("\n"):
        if "mean absolute difference:" in line:
            diff_value = float(line.split(": ")[1])
            assert diff_value > 0.0


def test_simulate_dummy_optimization(device):
    """Test dummy optimization simulation."""
    # Create activations
    activations = OptimizablePromptEmbeddings(
        hidden_size=64, num_layers=2, num_tokens=10, device=device
    )

    # Store original values
    original_values = [act.clone() for act in activations.activations]

    # Run dummy optimization
    simulate_dummy_optimization(activations)

    # Check that activations were modified
    for i, (original, modified) in enumerate(
        zip(original_values, activations.activations)
    ):
        diff = torch.mean(torch.abs(modified - original)).item()
        assert diff > 0.0, f"Layer {i} was not modified"
        assert (
            diff < 0.02
        ), f"Layer {i} was modified too much"  # Should be small changes


def test_save_loss_plot_without_matplotlib(temp_dir, capsys):
    """Test loss plot saving when matplotlib is not available."""
    losses = [10.0, 8.5, 7.2, 6.1, 5.5, 5.2, 5.0, 4.9, 4.8, 4.7]

    # set USE_MATPLOTLIB to False for this test only
    with patch("optimized_prompting.demo.USE_MATPLOTLIB", False):
        save_loss_plot(losses, "Test Target", temp_dir)

        captured = capsys.readouterr()
        assert "Matplotlib not available" in captured.out


def test_save_loss_plot_with_matplotlib(temp_dir):
    """Test loss plot saving when matplotlib is available."""
    losses = [10.0, 8.5, 7.2, 6.1, 5.5, 5.2, 5.0, 4.9, 4.8, 4.7]

    if USE_MATPLOTLIB:

        # matplotlib is available, test normal operation
        save_loss_plot(losses, "Test Target", temp_dir)

        # Check that plot file was created
        plot_path = os.path.join(temp_dir, "optimization_loss.png")
        assert os.path.exists(plot_path)
    else:
        # Skip this test if matplotlib is not installed
        pytest.skip("matplotlib not available")


def test_argmax_decode_activations_core_function(device):
    """Test core argmax decoding function logic."""
    hidden_size = 768  # matching facebook/opt-125m
    activations = OptimizablePromptEmbeddings(
        hidden_size=hidden_size, num_layers=2, num_tokens=10, device=device
    )

    # Test the core function directly
    # Note: This will fail with a dummy model name, so we use a real model name
    # In a real test environment, you might want to mock the model loading
    model_name = "facebook/opt-125m"  # Small public model

    try:
        # This tests that the function is callable and returns a string
        result = argmax_decode_activations(activations, model_name, device)
        assert isinstance(
            result, str
        ), "argmax_decode_activations should return a string"

        # Test that it's equivalent to calling the method directly on activations
        direct_result = activations.argmax_decode(model_name=model_name, device=device)
        assert (
            result == direct_result
        ), "Core function should be equivalent to direct method call"

    except Exception as e:
        # If the model can't be loaded (e.g., no internet, not available), skip the test
        skip_if_offline(e)


def test_activations_clone(device):
    """Test that cloning activations creates independent copies."""
    original = OptimizablePromptEmbeddings(
        hidden_size=64, num_layers=2, num_tokens=10, device=device
    )

    # Clone the activations
    cloned = original.clone()

    # Modify the cloned activations
    with torch.no_grad():
        for activation in cloned.activations:
            activation += 1.0

    # Check that original activations were not modified
    for orig_act, clone_act in zip(original.activations, cloned.activations):
        assert not torch.allclose(orig_act, clone_act)
        assert torch.allclose(clone_act - orig_act, torch.ones_like(orig_act))


def test_activation_shapes(device):
    """Test that activations have expected shapes."""
    hidden_size = 128
    num_layers = 4
    num_tokens = 20

    activations = OptimizablePromptEmbeddings(
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_tokens=num_tokens,
        device=device,
    )

    # check number of layers.
    # there should be one for the input and one for the output of each layer
    assert len(activations.activations) == num_layers + 1

    # Check shape of each layer
    for i, activation in enumerate(activations.activations):
        expected_shape = (num_tokens, hidden_size)
        assert (
            activation.shape == expected_shape
        ), f"Layer {i} has unexpected shape: {activation.shape} != {expected_shape}"


def test_device_placement():
    """Test that activations are placed on correct device."""
    # Test CPU device
    cpu_activations = OptimizablePromptEmbeddings(
        hidden_size=64, num_layers=2, num_tokens=10, device=torch.device("cpu")
    )

    for activation in cpu_activations.activations:
        assert activation.device.type == "cpu"

    # Test CUDA device if available
    if torch.cuda.is_available():
        cuda_device = torch.device("cuda")
        cuda_activations = OptimizablePromptEmbeddings(
            hidden_size=64, num_layers=2, num_tokens=10, device=cuda_device
        )

        for activation in cuda_activations.activations:
            assert activation.device.type == "cuda"


def test_argmax_round_trip(device):
    """Test that argmax decoding correctly reconstructs text from embeddings."""
    # Test texts of varying lengths
    test_texts = [
        "Hello world",
        "The quick brown fox",
        "AI is transforming the world",
        "What is the meaning of life?",
    ]

    model_name = "facebook/opt-125m"  # Small public model

    for test_text in test_texts:
        try:
            # Create embeddings from text
            embeddings_obj = OptimizablePromptEmbeddings.from_text(
                test_text, model_name=model_name, device=device, dtype=torch.float32
            )

            # Decode back to text using argmax
            decoded_text = embeddings_obj.argmax_decode(
                model_name=model_name, device=device
            )

            # The decoded text should match the original
            # Note: Some models may have slight differences in whitespace or special tokens
            assert decoded_text.strip() == test_text.strip(), (
                f"Argmax round trip failed for '{test_text}': "
                f"got '{decoded_text}' instead"
            )

        except Exception as e:
            # If the model can't be loaded (e.g., no internet), skip the test
            skip_if_offline(e)

    # Test with perturbation
    test_text = "Hello world"
    try:
        embeddings_obj = OptimizablePromptEmbeddings.from_text(
            test_text, model_name=model_name, device=device, dtype=torch.float32
        )

        # Add small noise to embeddings
        with torch.no_grad():
            original_embeddings = embeddings_obj.activations[0].clone()
            embeddings_obj.activations[0] += (
                torch.randn_like(embeddings_obj.activations[0]) * 0.05
            )

        # Decode perturbed embeddings
        perturbed_decoded = embeddings_obj.argmax_decode(
            model_name=model_name, device=device
        )

        # With small perturbation, we might get slightly different text
        # but it should still be similar (this is a weaker test)
        assert isinstance(
            perturbed_decoded, str
        ), "Perturbed decoding should return a string"

        # Restore original and verify exact match again
        with torch.no_grad():
            embeddings_obj.activations[0].data = original_embeddings

        restored_decoded = embeddings_obj.argmax_decode(
            model_name=model_name, device=device
        )

        assert (
            restored_decoded.strip() == test_text.strip()
        ), "Restoring original embeddings should give exact match"

    except Exception as e:
        skip_if_offline(e)
