#!/usr/bin/env python3
"""
Demo script for using OptimizablePromptActivations.

This script demonstrates how to create, save, load, and use
optimizable prompt activations from the optimized_prompting library.
"""

import argparse
import os

import torch
from optimized_prompting import OptimizablePromptActivations


def main():
    """Run a demonstration of OptimizablePromptActivations."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Demonstrate OptimizablePromptActivations")
    parser.add_argument(
        "--use-real-model", action="store_true", help="Use the real Llama v3 model instead of a dummy model"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="meta-llama/Llama-3-8B",
        help="Model name to use when --use-real-model is specified",
    )
    args = parser.parse_args()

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
        print("Attempting to create optimizable prompt activations...")

        if args.use_real_model:
            try:
                print(f"Using real model: {args.model_name}")
                # Import required libraries for using the real model
                try:
                    from transformers import AutoModelForCausalLM
                    from transformers import AutoTokenizer
                except ImportError:
                    print("Error: transformers library is required to use the real model.")
                    print("Please install it with: pip install transformers")
                    return

                # Check if the model is available
                print("Loading model and tokenizer...")
                try:
                    # Create activations from the real model
                    activations = OptimizablePromptActivations.from_text(
                        text=prompt_text, model_name=args.model_name, device=device
                    )
                    print(f"Successfully created activations with shape: {activations.activations[0].shape}")
                except Exception as e:
                    print(f"Error loading the real model: {e}")
                    print("Falling back to dummy model...")
                    # Fall back to dummy model
                    activations = OptimizablePromptActivations(
                        hidden_size=128, num_layers=4, num_tokens=20, device=device
                    )
                    print(f"Created dummy activations with shape: {activations.activations[0].shape}")
            except Exception as e:
                print(f"Error using real model: {e}")
                print("Falling back to dummy model...")
                activations = OptimizablePromptActivations(hidden_size=128, num_layers=4, num_tokens=20, device=device)
                print(f"Created dummy activations with shape: {activations.activations[0].shape}")
        else:
            # Use dummy model for demonstration purposes
            print("Creating a small random instance for demonstration purposes...")
            activations = OptimizablePromptActivations(hidden_size=128, num_layers=4, num_tokens=20, device=device)
            print(f"Successfully created dummy activations with shape: {activations.activations[0].shape}")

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
        print(f"Original activation[0][0, 0]: {activations.activations[0][0, 0].item()}")
        print(f"Cloned activation[0][0, 0]: {cloned_activations.activations[0][0, 0].item()}")

        # Demonstrate optimization of activations
        print("\n6. Demonstrating optimization of activations")
        try:
            # Target text that we want the model to generate
            target_text = "This is a demonstration of optimizing prompt activations."
            print(f"Target text: {target_text}")

            if args.use_real_model:
                print("Note: Real optimization would be performed with the loaded model.")
                print("This is not implemented in this demo for performance reasons.")
            else:
                print("Note: Optimization requires a real model. This is a simulated demonstration.")

            print("In a real scenario, the optimization would modify the activations to")
            print("increase the likelihood of generating the target text.")

            # Simulate optimization by making small random changes
            print("\nSimulating optimization by making small random changes...")
            optimized_activations = cloned_activations.clone()
            with torch.no_grad():
                for i in range(len(optimized_activations.activations)):
                    # Add small random noise to simulate optimization
                    noise = torch.randn_like(optimized_activations.activations[i]) * 0.01
                    optimized_activations.activations[i] += noise

            # Compare original and "optimized" activations
            print("\nComparing original vs 'optimized' activations:")
            for i in range(len(cloned_activations.activations)):
                diff = torch.mean(torch.abs(optimized_activations.activations[i] - cloned_activations.activations[i]))
                print(f"Layer {i} mean absolute difference: {diff.item():.6f}")

            # Save the optimized activations
            optimized_save_path = "demo_optimized_activations.pt"
            print(f"\nSaving optimized activations to {optimized_save_path}")
            optimized_activations.save(optimized_save_path)
            print("Optimized activations saved successfully")

        except NotImplementedError as e:
            print(f"Optimization functionality is not fully implemented: {e}")
            print("This is expected in the demo as it requires model-specific adaptations.")

        # Clean up
        if os.path.exists(save_path):
            os.remove(save_path)
            print(f"\nRemoved temporary file: {save_path}")

        # Clean up optimized activations file if it exists
        if "optimized_save_path" in locals() and os.path.exists(optimized_save_path):
            os.remove(optimized_save_path)
            print(f"Removed temporary file: {optimized_save_path}")

    except NotImplementedError as e:
        print(f"Some functionality is not yet implemented: {e}")
    except Exception as e:
        print(f"An error occurred: {e}")
    print("\nDemo completed!")
    print("-" * 50)
    print(
        """
Next steps:
1. Use a real language model to test the optimization functionality
2. Implement model-specific adaptations for the forward method
3. Implement the to_text method to convert optimized activations back to text
"""
    )


if __name__ == "__main__":
    main()
