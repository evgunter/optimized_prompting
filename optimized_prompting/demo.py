#!/usr/bin/env python3
"""
Demo script for using OptimizablePromptActivations.

This script demonstrates how to create, save, load, and use
optimizable prompt activations from the optimized_prompting library.
"""

import argparse
import os
import sys

import torch
from optimized_prompting import OptimizablePromptActivations, compute_loss

# Global cache directory for storing model outputs and activations
CACHE_DIR = ".model-cache"


class ModelLoadingError(Exception):
    """Exception raised when there is an error loading a model."""


def create_activations_and_model(args, device, prompt_text):
    """Create activations and load model based on arguments.
    
    Returns:
        tuple: (activations, model, tokenizer, model_name) or None if error
    """
    if args.use_real_model:
        # If user requested a public model, override the default
        if args.use_public_model:
            model_name = (
                "facebook/opt-125m"  # Small public model that doesn't require login
            )
            print(f"Using publicly available model: {model_name}")
        else:
            model_name = args.model_name
            print(f"Using specified model: {model_name}")

        # Import required libraries for using the real model
        from transformers import AutoModelForCausalLM
        from transformers import AutoTokenizer

        # Check if the model is available
        print("Loading model and tokenizer...")
        try:
            # Load the model and tokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=(
                    torch.float16 if torch.cuda.is_available() else torch.float32
                ),
                device_map=device,
            )

            # Create activations from the real model
            activations = OptimizablePromptActivations.from_text(
                text=prompt_text, model_name=model_name, device=device
            )
            print(
                f"Successfully created activations with shape: {activations.activations[0].shape}"
            )
            return activations, model, tokenizer, model_name
        except Exception as e:
            error_msg = f"""Error loading the model: {e}

            Possible solutions:
            1. If using a gated model like Llama-3:
            - Make sure you've accepted the model license on Hugging Face
            - Set up your Hugging Face token with: huggingface-cli login
            - Or set the HF_TOKEN environment variable
            2. Try using a publicly available model with: --use-public-model
            3. Check your internet connection
            """
            raise ModelLoadingError(error_msg) from e

    elif args.use_dummy:
        # Use dummy model for demonstration purposes
        print("Creating a small random instance for demonstration purposes...")
        activations = OptimizablePromptActivations(
            hidden_size=128, num_layers=4, num_tokens=20, device=device
        )
        print(
            f"Successfully created dummy activations with shape: {activations.activations[0].shape}"
        )

        # For dummy model, we need to create dummy model and tokenizer objects
        from transformers import AutoModelForCausalLM
        from transformers import AutoTokenizer

        model_name = "facebook/opt-125m"  # Use a small model as reference
        print(f"Loading dummy model and tokenizer based on {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, device_map=device)
        return activations, model, tokenizer, model_name
    else:
        # Neither --use-real-model nor --use-dummy was specified
        print("Error: You must specify either --use-real-model or --use-dummy")
        print("Use --use-real-model to use an actual language model")
        print("Use --use-dummy to use a dummy model for demonstration purposes")
        return None


def save_and_load_activations(activations, cache_dir):
    """Save activations to file and return the save path."""
    save_path = os.path.join(cache_dir, "demo_activations.pt")
    print(f"\n2. Saving activations to {save_path}")
    activations.save(save_path)
    print("Activations saved successfully")
    return save_path


def optimize_activations(
    optimized_activations,
    model,
    tokenizer,
    target_text,
    prompt_text,
    device,
    learning_rate,
    num_steps,
    verbose,
):
    """Optimize activations to maximize probability of generating target text.
    
    Returns:
        list: Loss values for each optimization step
    """
    print(
        "\nPerforming optimization to maximize the probability of generating the target text..."
    )

    # Tokenize the target text
    target_tokens = tokenizer(target_text, return_tensors="pt").input_ids.to(device)

    # Optimization loop
    optimizer = torch.optim.Adam(
        optimized_activations.parameters(), lr=learning_rate
    )

    # Track losses for reporting
    losses = []

    for step in range(num_steps):
        optimizer.zero_grad()

        # Forward pass using our custom activations
        # Since we're optimizing the full prompt, we need to pass the full target
        outputs = optimized_activations.forward(model, target_tokens[:, :-1])
        # The prompt_length should be the number of tokens in the optimized prompt
        loss = compute_loss(
            outputs,
            target_tokens,
            optimized_activations.num_tokens,
            tokenizer,
            device,
        )

        # Backward pass and optimization step
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        # Print progress
        if (
            verbose
            or step == 0
            or step == num_steps - 1
            or (step + 1) % 10 == 0
        ):
            print(f"Step {step + 1}/{num_steps}, Loss: {loss.item():.4f}")

    return losses


def save_loss_plot(losses, target_text, cache_dir):
    """Save a plot of the optimization loss curve."""
    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 5))
        plt.plot(losses)
        plt.title(f"Loss during optimization for '{target_text}'")
        plt.xlabel("Step")
        plt.ylabel("Loss")
        plt.grid(True)
        loss_plot_path = os.path.join(cache_dir, "optimization_loss.png")
        plt.savefig(loss_plot_path)
        plt.close()
        print(f"\nLoss curve saved to {loss_plot_path}")
    except ImportError:
        print("\nMatplotlib not available. Skipping loss curve visualization.")


def generate_and_evaluate_text(
    optimized_activations, model, tokenizer, target_text, device
):
    """Generate text using optimized activations and evaluate results."""
    print("\nGenerating text with optimized activations...")
    # We don't need to re-tokenize since the prompt already includes the question
    # Just generate continuation from the optimized prompt activations

    # Create dummy input_ids to trigger continuation generation
    # We use a single token to trigger generation after our prompt
    continuation_start = tokenizer.encode(
        " ", add_special_tokens=False, return_tensors="pt"
    ).to(device)

    # Use the forward method with continuation tokens
    outputs = optimized_activations.forward(model, input_ids=continuation_start)

    # Get the logits and generate the next token predictions
    # We'll use a simple greedy decoding for clarity
    with torch.no_grad():
        generated_tokens = []
        current_token = continuation_start

        for _ in range(20):  # Generate up to 20 tokens
            outputs = optimized_activations.forward(model, input_ids=current_token)
            next_token_logits = outputs.logits[0, -1, :]
            next_token = torch.argmax(
                next_token_logits, dim=-1, keepdim=True
            ).unsqueeze(0)
            generated_tokens.append(next_token)

            # Stop if we generate an EOS token
            if next_token.item() == tokenizer.eos_token_id:
                break

            # Prepare for next iteration
            current_token = torch.cat([current_token, next_token], dim=1)

        # Decode the generated tokens
        if generated_tokens:
            generated_ids = torch.cat(generated_tokens, dim=1)
            generated_text = tokenizer.decode(
                generated_ids[0], skip_special_tokens=True
            )
        else:
            generated_text = "[No tokens generated]"

    print(f"\nGenerated text: {generated_text}")

    # Check if the target text appears in the generated text
    if target_text.lower() in generated_text.lower():
        print(
            f"\nSuccess! The target text '{target_text}' appears in the generated output."
        )
    else:
        print(
            f"\nThe target text '{target_text}' does not appear in the generated output."
        )
        print(
            "This is expected as the optimization process is complex and may require more steps or tuning."
        )


def simulate_dummy_optimization(optimized_activations):
    """Simulate optimization for dummy model."""
    print("\nUsing dummy model. Simulating optimization...")
    print("In a real scenario, the optimization would modify the activations to")
    print("increase the likelihood of generating the target text.")

    # Simulate optimization by making small random changes
    print("\nSimulating optimization by making small random changes...")
    with torch.no_grad():
        for optimized_activation in optimized_activations.activations:
            # Add small random noise to simulate optimization
            noise = torch.randn_like(optimized_activation) * 0.01
            optimized_activation += noise  # type: ignore


def compare_activations(original_activations, optimized_activations):
    """Compare original and optimized activations."""
    for i, _ in enumerate(original_activations.activations):
        diff = torch.mean(
            torch.abs(optimized_activations.activations[i] - original_activations.activations[i])
        )
        print(f"Layer {i} mean absolute difference: {diff.item():.6f}")


def demonstrate_argmax_decoding(
    activations, use_real_model, model_name, device, prompt_text
):
    """Demonstrate argmax decoding from activations."""
    print("\n7. Demonstrating argmax decoding from activations")

    # Test argmax decoding on original activations
    if use_real_model:
        print("\nDecoding original activations back to text using argmax...")
        original_decoded = activations.argmax_decode(
            model_name=model_name, device=device
        )
        print(f"Original prompt was: {prompt_text.strip()}")
        print(f"Argmax decoded text: {original_decoded}")
    else:
        print(
            "\nUsing dummy model - argmax decoding would work similarly with a real model"
        )
        print("The argmax decoder takes the most likely token at each position")
        print("based on the logits computed from the stored activations.")


def create_argument_parser():
    """Create and return the argument parser for the demo script."""
    parser = argparse.ArgumentParser(
        description="Demonstrate OptimizablePromptActivations"
    )
    parser.add_argument(
        "--use-real-model",
        action="store_true",
        help="Use a real model instead of a dummy model",
    )
    parser.add_argument(
        "--use-dummy",
        action="store_true",
        help="Use a dummy model for demonstration purposes",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="meta-llama/Llama-3.2-1B",
        help="Model name to use when --use-real-model is specified",
    )
    parser.add_argument(
        "--use-public-model",
        action="store_true",
        help="Use a publicly available model (no login required)",
    )
    parser.add_argument(
        "--target-text",
        type=str,
        default="Golden Gate Bridge",
        help="Target text to optimize for",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.01,
        help="Learning rate for optimization",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=10,
        help="Number of optimization steps",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed progress during optimization",
    )
    return parser


def main():
    """Run a demonstration of OptimizablePromptActivations."""
    # Parse command line arguments
    parser = create_argument_parser()
    args = parser.parse_args()

    # Check for conflicting arguments
    if args.use_real_model and args.use_dummy:
        print("Error: Cannot specify both --use-real-model and --use-dummy")
        return 1

    print("Demonstration of OptimizablePromptActivations")
    print("-" * 50)

    # Check if CUDA is available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    prompt_text = """You are an AI assistant that helps users with questions about landmarks.
    Please provide clear, concise, and accurate responses.

    User: What is a famous landmark in San Francisco?
    Assistant:
    """

    print("\n1. Creating optimizable prompt activations from combined prompt")
    print(f"Full prompt text: {prompt_text}")

    # Create optimizable prompt activations from text
    print("Attempting to create optimizable prompt activations...")

    # Create activations and load model
    result = create_activations_and_model(args, device, prompt_text)
    if result is None:
        return 1
    activations, model, tokenizer, model_name = result

    # Ensure the cache directory exists
    os.makedirs(CACHE_DIR, exist_ok=True)

    # Save the activations to a file
    save_path = save_and_load_activations(activations, CACHE_DIR)

    # Demonstrate optimization of activations
    print("\nDemonstrating optimization of activations")

    # Target text that we want the model to generate
    target_text = args.target_text
    print(f"Target text: {target_text}")

    # Create a copy for optimization
    optimized_activations = activations.clone()

    # Perform optimization
    if args.use_real_model and model is not None and tokenizer is not None:
        losses = optimize_activations(
            optimized_activations,
            model,
            tokenizer,
            target_text,
            prompt_text,
            device,
            args.learning_rate,
            args.num_steps,
            args.verbose,
        )
        
        # Save loss plot
        save_loss_plot(losses, target_text, CACHE_DIR)
        
        # Generate text with optimized activations
        generate_and_evaluate_text(
            optimized_activations,
            model,
            tokenizer,
            target_text,
            device,
        )
    elif args.use_dummy:
        simulate_dummy_optimization(optimized_activations)

    # Compare activations
    compare_activations(activations, optimized_activations)

    # Demonstrate argmax decoding
    demonstrate_argmax_decoding(
        activations, args.use_real_model, model_name, device, prompt_text
    )

    # Save the optimized activations
    optimized_save_path = os.path.join(CACHE_DIR, "demo_optimized_activations.pt")
    print(f"\n8. Saving optimized activations to {optimized_save_path}")
    optimized_activations.save(optimized_save_path)
    print("Optimized activations saved successfully")

    # Files are saved in .model-cache directory for future use
    print(f"\nActivations saved in cache directory: {save_path}")
    print(f"Optimized activations saved in cache directory: {optimized_save_path}")

    print("\nDemo completed!")
    print("-" * 50)
    print(
        """
Summary of implemented features:
1. ✓ Create optimizable prompt activations from text
2. ✓ Save and load activations to/from files  
3. ✓ Clone activations for independent manipulation
4. ✓ Optimize activations using gradient descent
5. ✓ Argmax decoding from activations back to text

Next steps:
1. Improve the argmax decoder with better handling of model architectures
2. Implement more sophisticated decoding methods (beam search, nucleus sampling)
3. Experiment with different target texts and optimization parameters
"""
    )


if __name__ == "__main__":
    sys.exit(main() or 0)
