#!/usr/bin/env python3
"""
Unit tests for demo.py functions that don't require a real model.
"""

import os
import tempfile
import shutil
from unittest.mock import patch

import pytest
import torch
from optimized_prompting import OptimizablePromptEmbeddings, PromptOptimizationConfig
from optimized_prompting.demo import (
    USE_PLOTLY,
    create_argument_parser,
    save_and_load_activations,
    compare_activations,
    simulate_dummy_optimization,
    save_loss_plot,
)

# set to True to not require tests which load models to pass
OFFLINE = False


def skip_if_offline(e):
    if OFFLINE:
        pytest.skip(f"Test failed, possibly because of no internet: {e}")
    else:
        raise e


def create_dummy_activations(hidden_size=64, num_layers=2, num_tokens=10, device=None):
    """Helper to create dummy activations with the new API."""
    config = PromptOptimizationConfig.dummy_config(
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_tokens=num_tokens,
        device=device or torch.device("cpu"),
    )
    return OptimizablePromptEmbeddings.from_config(config, initialize_random=True)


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


def test_save_and_load_activations(temp_dir):
    """Test saving activations to file."""
    # Create dummy activations
    activations = create_dummy_activations(hidden_size=16, num_layers=2, num_tokens=10)

    # Save activations
    save_path = save_and_load_activations(activations, temp_dir)

    # Check that file was created
    assert os.path.exists(save_path)
    assert save_path == os.path.join(temp_dir, "demo_activations.pt")

    # Verify we can load the saved activations
    loaded_activations = OptimizablePromptEmbeddings.load(save_path)
    assert len(loaded_activations.activations) == len(activations.activations)
    assert loaded_activations.activations[0].shape == activations.activations[0].shape


def test_compare_activations(capsys):
    """Test comparing original and optimized activations."""
    # Create two sets of activations
    original = create_dummy_activations(hidden_size=64, num_layers=2, num_tokens=10)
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


def test_simulate_dummy_optimization():
    """Test dummy optimization simulation."""
    # Create activations
    activations = create_dummy_activations(hidden_size=64, num_layers=2, num_tokens=10)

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


def test_save_loss_plot_without_plotly(temp_dir, capsys):
    """Test loss plot saving when plotly is not available."""
    losses = [10.0, 8.5, 7.2, 6.1, 5.5, 5.2, 5.0, 4.9, 4.8, 4.7]

    # set USE_PLOTLY to False for this test only
    with patch("optimized_prompting.demo.USE_PLOTLY", False):
        save_loss_plot(losses, "Test Target", temp_dir)

        captured = capsys.readouterr()
        assert "Plotly not available" in captured.out


def test_save_loss_plot_with_plotly(temp_dir):
    """Test loss plot saving when plotly is available."""
    losses = [10.0, 8.5, 7.2, 6.1, 5.5, 5.2, 5.0, 4.9, 4.8, 4.7]

    if USE_PLOTLY:

        # plotly is available, test normal operation
        save_loss_plot(losses, "Test Target", temp_dir)

        # Check that plot file was created (now .html instead of .png)
        plot_path = os.path.join(temp_dir, "optimization_loss.html")
        assert os.path.exists(plot_path)
    else:
        # Skip this test if plotly is not installed
        pytest.skip("plotly not available")


def test_activations_clone():
    """Test that cloning activations creates independent copies."""
    original = create_dummy_activations(hidden_size=64, num_layers=2, num_tokens=10)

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


def test_activation_shapes():
    """Test that activations have expected shapes."""
    hidden_size = 128
    num_layers = 4
    num_tokens = 20

    activations = create_dummy_activations(
        hidden_size=hidden_size, num_layers=num_layers, num_tokens=num_tokens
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


def test_device_placement_cpu():
    """Test that activations are placed on correct device."""
    # Test CPU device
    cpu_activations = create_dummy_activations(
        hidden_size=64, num_layers=2, num_tokens=10, device=torch.device("cpu")
    )

    for activation in cpu_activations.activations:
        assert activation.device.type == "cpu"


def test_device_placement_cuda():
    """Test that activations are placed on correct device."""
    # Test CUDA device if available
    if torch.cuda.is_available():
        cuda_device = torch.device("cuda")
        cuda_activations = create_dummy_activations(
            hidden_size=64, num_layers=2, num_tokens=10, device=cuda_device
        )

        for activation in cuda_activations.activations:
            assert activation.device.type == "cuda"
    else:
        pytest.skip("CUDA not available")


def test_cosine_similarity_round_trip():
    """Test that cosine similarity decoding correctly reconstructs text from embeddings.

    Note: We use cosine similarity (not argmax via LM head) for round-trip because
    the LM head predicts *next* tokens, not the current tokens. Cosine similarity
    with the embedding matrix correctly reconstructs the original tokens.
    """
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
                test_text, model_name=model_name, dtype=torch.float32
            )

            # Decode back to text using cosine similarity with embedding matrix
            decoded_text = embeddings_obj.to_text(method="cosine")

            # The decoded text should match the original
            # Note: Some models may have slight differences in whitespace or special tokens
            assert decoded_text.strip() == test_text.strip(), (
                f"Cosine similarity round trip failed for '{test_text}': "
                f"got '{decoded_text}' instead"
            )

        except Exception as e:
            # If the model can't be loaded (e.g., no internet), skip the test
            skip_if_offline(e)

    # Test with perturbation
    test_text = "Hello world"
    try:
        embeddings_obj = OptimizablePromptEmbeddings.from_text(
            test_text,
            model_name=model_name,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

        # Add small noise to embeddings
        with torch.no_grad():
            original_embeddings = embeddings_obj.activations[0].clone()
            embeddings_obj.activations[0] += (
                torch.randn_like(embeddings_obj.activations[0]) * 0.05
            )

        # Decode perturbed embeddings
        perturbed_decoded = embeddings_obj.to_text(method="cosine")

        # With small perturbation, we might get slightly different text
        # but it should still be similar (this is a weaker test)
        assert isinstance(
            perturbed_decoded, str
        ), "Perturbed decoding should return a string"

        # Restore original and verify exact match again
        with torch.no_grad():
            embeddings_obj.activations[0].data = original_embeddings

        restored_decoded = embeddings_obj.to_text(method="cosine")

        assert (
            restored_decoded.strip() == test_text.strip()
        ), "Restoring original embeddings should give exact match"

    except Exception as e:
        skip_if_offline(e)
