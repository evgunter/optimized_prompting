#!/usr/bin/env python3
"""
Demo script for using OptimizablePromptActivations.

This script demonstrates how to create, save, load, and use
optimizable prompt activations from the optimized_prompting library.
"""

import os

import torch
from optimized_prompting import OptimizablePromptActivations


def main():
    """Run a demonstration of OptimizablePromptActivations."""
    print("Demonstration of OptimizablePromptActivations")
    print("-" * 50)

    # Check if CUDA is available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Example prompt text
    prompt_text = """
    You are an AI assistant that helps users with programming questions.
    Please provide clear, concise, and accurate responses.
    """

    print("\n1. Creating optimizable prompt activations from text")
    print(f"Prompt text: {prompt_text}")

    try:
        # Create optimizable prompt activations from text
        # Note: This requires access to the Llama model
        print("Attempting to create optimizable prompt activations...")

        # In a real scenario, you would use:
        # activations = OptimizablePromptActivations.from_text(
        #     text=prompt_text,
        #     model_name="meta-llama/Llama-3-8B",
        #     device=device
        # )
        # For demo purposes, we'll create a small random instance
        print("Creating a small random instance for demonstration purposes...")
        activations = OptimizablePromptActivations(
            hidden_size=128, num_layers=4, num_tokens=20, device=device
        )

        print(
            f"Successfully created activations with shape: {activations.activations[0].shape}"
        )

        # Save the activations to a file
        save_path = "demo_activations.pt"
        print(f"\n2. Saving activations to {save_path}")
        activations.save(save_path)
        print("Activations saved successfully")

        # Load the activations from the file
        print(f"\n3. Loading activations from {save_path}")
        loaded_activations = OptimizablePromptActivations.load(save_path, device=device)
        print("Activations loaded successfully")
        print(f"Loaded activations shape: {loaded_activations.activations[0].shape}")

        # Create a clone of the activations
        print("\n4. Creating a clone of the activations")
        cloned_activations = activations.clone()
        print(f"Cloned activations shape: {cloned_activations.activations[0].shape}")

        # Demonstrate that the clone is independent
        print("\n5. Demonstrating independence of the clone")
        # Modify the original
        with torch.no_grad():
            activations.activations[0][0, 0] = 999.0
        print(
            f"Original activation[0][0, 0]: {activations.activations[0][0, 0].item()}"
        )
        print(
            f"Cloned activation[0][0, 0]: {cloned_activations.activations[0][0, 0].item()}"
        )
        # Clean up
        if os.path.exists(save_path):
            os.remove(save_path)
            print(f"\nRemoved temporary file: {save_path}")
    except NotImplementedError as e:
        print(f"Some functionality is not yet implemented: {e}")
    except Exception as e:
        print(f"An error occurred: {e}")
    print("\nDemo completed!")
    print("-" * 50)
    print(
        """
Next steps:
1. Implement optimization of the activations using gradient descent
2. Implement the forward method to use the activations with a model
3. Implement the to_text method to convert optimized activations back to text
"""
    )


if __name__ == "__main__":
    main()
