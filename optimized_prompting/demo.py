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
from optimized_prompting import OptimizablePromptActivations

# Global cache directory for storing model outputs and activations
CACHE_DIR = ".model-cache"


class ModelLoadingError(Exception):
    """Exception raised when there is an error loading a model."""


def main():
    """Run a demonstration of OptimizablePromptActivations."""
    # Parse command line arguments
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
        default=50,
        help="Number of optimization steps",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed progress during optimization",
    )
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

    # Example prompt text
    prompt_text = """
    You are an AI assistant that helps users with questions about landmarks.
    Please provide clear, concise, and accurate responses.
    """

    print("\n1. Creating optimizable prompt activations from text")
    print(f"Prompt text: {prompt_text}")

    # Create optimizable prompt activations from text
    print("Attempting to create optimizable prompt activations...")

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
    else:
        # Neither --use-real-model nor --use-dummy was specified
        print("Error: You must specify either --use-real-model or --use-dummy")
        print("Use --use-real-model to use an actual language model")
        print("Use --use-dummy to use a dummy model for demonstration purposes")
        return 1

    # Ensure the cache directory exists
    os.makedirs(CACHE_DIR, exist_ok=True)
    
    # Save the activations to a file
    save_path = os.path.join(CACHE_DIR, "demo_activations.pt")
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
    print(
        f"Cloned activation[0][0, 0]: {cloned_activations.activations[0][0, 0].item()}"
    )

    # Demonstrate optimization of activations
    print("\n6. Demonstrating optimization of activations")

    # Target text that we want the model to generate
    target_text = args.target_text
    print(f"Target text: {target_text}")

    # Create a copy for optimization
    optimized_activations = cloned_activations.clone()

    if args.use_real_model and model is not None and tokenizer is not None:
        print(
            "\nPerforming actual optimization to maximize the probability of generating the target text..."
        )

        # Tokenize the target text
        target_tokens = tokenizer(target_text, return_tensors="pt").input_ids.to(device)

        # Define a function to evaluate the model and compute loss
        def compute_loss(model_outputs, target_ids):
            """
            Compute the cross-entropy loss for the continuation tokens only.
            
            The model output contains both prompt activations and continuation tokens.
            We only want to optimize based on how well the continuation matches our target.
            
            Process:
            1. Extract continuation logits (skip prompt tokens)
            2. Pad shorter sequence to match longer one using appropriate tokens
            3. Compute cross-entropy loss on aligned sequences
            
            Args:
                model_outputs: Model outputs containing logits for full sequence
                target_ids: Target token IDs to optimize towards
                
            Returns:
                Cross-entropy loss computed only on continuation tokens
            """
            logits = model_outputs.logits
            loss_fct = torch.nn.CrossEntropyLoss()
            
            # Extract continuation logits (skip prompt tokens)
            # The logits sequence is: [prompt_tokens, continuation_tokens]
            # We only compute loss on the continuation part
            prompt_length = optimized_activations.num_tokens
            continuation_logits = logits[:, prompt_length:, :]
            
            # Prepare target tokens (skip first token for next-token prediction)
            target_continuation = target_ids[:, 1:]
            
            continuation_length = continuation_logits.shape[1]
            target_length = target_continuation.shape[1]
            
            if continuation_length <= 0:
                # No continuation tokens to compute loss on
                return torch.tensor(0.0, device=device, requires_grad=True)
            
            # Handle length mismatches with padding
            if continuation_length > target_length:
                # Continuation is longer than target - pad target with EOS tokens
                # This encourages the model to generate EOS when target sequence ends
                pad_length = continuation_length - target_length
                eos_padding = torch.full(
                    (target_continuation.shape[0], pad_length), 
                    tokenizer.eos_token_id, 
                    device=device, 
                    dtype=target_continuation.dtype
                )
                padded_target = torch.cat([target_continuation, eos_padding], dim=1)
                relevant_logits = continuation_logits
                relevant_targets = padded_target
                
            elif target_length > continuation_length:
                # Target is longer than continuation - truncate target to match continuation
                # We can only compute loss on the tokens the model actually generated
                relevant_logits = continuation_logits
                relevant_targets = target_continuation[:, :continuation_length]
                
            else:
                # Lengths match - use as-is
                relevant_logits = continuation_logits
                relevant_targets = target_continuation
            
            # Compute cross-entropy loss
            loss = loss_fct(
                relevant_logits.contiguous().view(-1, relevant_logits.size(-1)),
                relevant_targets.contiguous().view(-1),
            )
            return loss

        # Optimization loop
        optimizer = torch.optim.Adam(
            optimized_activations.parameters(), lr=args.learning_rate
        )

        # Track losses for reporting
        losses = []

        for step in range(args.num_steps):
            optimizer.zero_grad()

            # Forward pass using our custom activations
            outputs = optimized_activations.forward(model, target_tokens[:, :-1])
            loss = compute_loss(outputs, target_tokens)

            # Backward pass and optimization step
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

            # Print progress
            if (
                args.verbose
                or step == 0
                or step == args.num_steps - 1
                or (step + 1) % 10 == 0
            ):
                print(f"Step {step + 1}/{args.num_steps}, Loss: {loss.item():.4f}")

        # Plot the loss curve if matplotlib is available
        try:
            import matplotlib.pyplot as plt

            plt.figure(figsize=(10, 5))
            plt.plot(losses)
            plt.title(f"Loss during optimization for '{target_text}'")
            plt.xlabel("Step")
            plt.ylabel("Loss")
            plt.grid(True)
            loss_plot_path = os.path.join(CACHE_DIR, "optimization_loss.png")
            plt.savefig(loss_plot_path)
            print(f"\nLoss curve saved to {loss_plot_path}")
        except ImportError:
            print("\nMatplotlib not available. Skipping loss curve visualization.")

        # Try to generate text using the optimized activations
        print("\nGenerating text with optimized activations...")
        # Use the optimized activations to generate text
        # This is a simplified approach and may not work perfectly
        input_ids = tokenizer(
            "What is a famous landmark in San Francisco?",
            return_tensors="pt",
        ).input_ids.to(device)

        # Try to use the forward method with the optimized activations
        outputs = optimized_activations.forward(model, input_ids)
        generated_ids = model.generate(
            inputs_embeds=outputs.hidden_states[-1],
            max_length=50,
            do_sample=True,
            top_p=0.9,
            temperature=0.7,
        )

        generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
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

    elif args.use_dummy:
        print("\nUsing dummy model. Simulating optimization...")
        print("In a real scenario, the optimization would modify the activations to")
        print("increase the likelihood of generating the target text.")

        # Simulate optimization by making small random changes
        print("\nSimulating optimization by making small random changes...")
        with torch.no_grad():
            for i in range(len(optimized_activations.activations)):
                # Add small random noise to simulate optimization
                noise = torch.randn_like(optimized_activations.activations[i]) * 0.01
                optimized_activations.activations[i] += noise

    # Compare original and "optimized" activations
    print("\nComparing original vs 'optimized' activations:")
    for i in range(len(cloned_activations.activations)):
        diff = torch.mean(
            torch.abs(
                optimized_activations.activations[i] - cloned_activations.activations[i]
            )
        )
        print(f"Layer {i} mean absolute difference: {diff.item():.6f}")

    # Demonstrate argmax decoding
    print("\n7. Demonstrating argmax decoding from activations")
    
    # Test argmax decoding on original activations
    if args.use_real_model and model is not None:
        print("\nDecoding original activations back to text using argmax...")
        try:
            original_decoded = activations.argmax_decode(
                model_name=model_name, device=device
            )
            print(f"Original prompt was: {prompt_text.strip()}")
            print(f"Argmax decoded text: {original_decoded}")
            
            # Test with different temperatures
            print("\nTesting different temperature values:")
            for temp in [0.5, 1.0, 1.5]:
                temp_decoded = activations.argmax_decode(
                    model_name=model_name, device=device, temperature=temp
                )
                print(f"Temperature {temp}: {temp_decoded}")
                
        except Exception as e:
            print(f"Error during argmax decoding: {e}")
            print("This might happen if the model architecture doesn't support the forward method properly.")
    
    elif args.use_dummy:
        print("\nUsing dummy model - argmax decoding would work similarly with a real model")
        print("The argmax decoder takes the most likely token at each position")
        print("based on the logits computed from the stored activations.")

    # Save the optimized activations
    optimized_save_path = os.path.join(CACHE_DIR, "demo_optimized_activations.pt")
    print(f"\n8. Saving optimized activations to {optimized_save_path}")
    optimized_activations.save(optimized_save_path)
    print("Optimized activations saved successfully")

    # Clean up
    if os.path.exists(save_path):
        os.remove(save_path)
        print(f"\nRemoved temporary file: {save_path}")

    # Clean up optimized activations file if it exists
    if os.path.exists(optimized_save_path):
        os.remove(optimized_save_path)
        print(f"Removed temporary file: {optimized_save_path}")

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
4. Add evaluation metrics for decoding quality
"""
    )


if __name__ == "__main__":
    sys.exit(main() or 0)
