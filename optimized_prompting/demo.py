#!/usr/bin/env python3
"""
Demo script for using OptimizablePromptEmbeddings.

This script demonstrates how to create, save, load, and use
optimizable prompt activations from the optimized_prompting library.
"""

import argparse
import os
import sys

try:
    import matplotlib.pyplot as plt

    USE_MATPLOTLIB = True
except ImportError:
    USE_MATPLOTLIB = False


import torch
from optimized_prompting import OptimizablePromptEmbeddings, compute_loss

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
            activations = OptimizablePromptEmbeddings.from_text(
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
        activations = OptimizablePromptEmbeddings(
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
    model_name,
    tokenizer,
    target_text,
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
    optimizer = torch.optim.Adam(optimized_activations.parameters(), lr=learning_rate)

    # Track losses for reporting
    losses = []

    for step in range(num_steps):
        optimizer.zero_grad()

        # Forward pass using our custom activations
        # Since we're optimizing the full prompt, we need to pass the full target
        # TODO: why is this passing the target at all? that seems wrong--we want to generate the target, not include it in the prompt.
        # outputs = optimized_activations.forward(model, target_tokens[:, :-1])

        outputs = optimized_activations.forward(
            model, torch.tensor([[]], dtype=torch.long, device=device)
        )

        DEMO_GENERATIONS = True
        if DEMO_GENERATIONS:
            decoded_optimized = optimized_activations.argmax_decode(
                model_name=model_name, device=device
            )
            print(f"\nargmax input at step {step}: '{decoded_optimized}'")

            # TODO: this would really be ideal with a diffusion model...
            # TODO: how do these approaches differ?
            generated_ids = model.generate(
                inputs_embeds=outputs.hidden_states[-1],
                max_new_tokens=50,
                # do_sample=True,
                do_sample=False,
                # top_p=0.9,
                # temperature=0.0,  # deterministic for easier debugging
            )
            decoded_outputs = tokenizer.decode(
                generated_ids[0], skip_special_tokens=True
            )
            print(f"\nGenerated text at step {step}: '{decoded_outputs}'")

            # decode outputs
            # print(
            #     f"\noutputs.hidden_states[-1].shape: {outputs.hidden_states[-1].shape}"
            # )
            # decoded_outputs = tokenizer.decode(
            #     outputs.hidden_states[-1][0], skip_special_tokens=True
            # )
            # print(f"\nGenerated text at step {step}: '{decoded_outputs}'")

        # The prompt_length should be the number of tokens in the optimized prompt
        # loss = compute_loss(
        #     outputs,
        #     target_tokens,
        #     optimized_activations.num_tokens,
        #     tokenizer,
        #     device,
        # )
        # TODO: understand above
        # TODO: fix this temporary
        # just compare the first target token to the first output logit
        print(
            f"\noutputs.hidden_states[-1].shape: {outputs.hidden_states[-1].shape}, dtype: {outputs.hidden_states[-1].dtype}"
        )
        print(
            f"\ntarget_tokens.shape: {target_tokens.shape}, dtype: {target_tokens.dtype}"
        )
        # decode the target tokens back into text
        # TODO remove
        target_text = tokenizer.decode(target_tokens[0], skip_special_tokens=True)
        print(f"\ntarget_text: {target_text}")

        # TODO: i don't want this, i want the number of tokens. how can i get that from the hidden states?
        embedding_dim = outputs.hidden_states[-1].shape[2]
        # TODO: actually use the built in methods for this

        target_token_onehot = torch.zeros(
            (1, embedding_dim),
            dtype=torch.float32,
            device=device,
        )
        target_token_onehot[0, target_tokens[0][0]] = 1.0
        print(
            f"target tokens onehot decoded: {tokenizer.decode(target_token_onehot.argmax(dim=1))}"
        )
        print(f"\ntarget_token_onehot.shape: {target_token_onehot.shape}")
        print(
            f"\noutputs.hidden_states[-1][:, -1].shape: {outputs.hidden_states[-1][:, -1].shape}"
        )
        print(f"\ntarget_token_onehot.dtype: {target_token_onehot.dtype}")

        # TODO: clean this up and rewrite it to use einops

        # TODO: which index?
        # loss = torch.nn.CrossEntropyLoss()(
        #     outputs.hidden_states[-1][:, -1], target_token_onehot
        # )
        loss = torch.nn.CrossEntropyLoss()(
            outputs.hidden_states[-1][:, 0], target_token_onehot
        )

        # Backward pass and optimization step
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        # Print progress
        if verbose or step == 0 or step == num_steps - 1 or (step + 1) % 10 == 0:
            print(f"Step {step + 1}/{num_steps}, Loss: {loss.item():.4f}")

    return losses


def save_loss_plot(losses, target_text, cache_dir):
    """Save a plot of the optimization loss curve."""
    if USE_MATPLOTLIB:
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
    else:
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

    # Try to use the forward method with the optimized activations
    outputs = optimized_activations.forward(model, continuation_start)
    generated_ids = model.generate(
        inputs_embeds=outputs.hidden_states[-1],
        max_new_tokens=50,
        do_sample=True,
        top_p=0.9,
        temperature=0.7,
    )

    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    print(f"\nGenerated text: '{generated_text}'")

    # Check if the target text appears in the generated text
    if target_text.lower() in generated_text.lower():
        print(
            f"\nSuccess! The target text '{target_text}' appears in the generated output."
        )
    else:
        print(
            f"\nThe target text '{target_text}' does not appear in the generated output."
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
            torch.abs(
                optimized_activations.activations[i]
                - original_activations.activations[i]
            )
        )
        print(f"Layer {i} mean absolute difference: {diff.item():.6f}")


def argmax_decode_activations(activations, model_name, device):
    """Core function to perform argmax decoding from activations.

    Args:
        activations: OptimizablePromptEmbeddings to decode
        model_name: Name of the model to use for decoding
        device: Device to run decoding on

    Returns:
        str: The decoded text
    """
    return activations.argmax_decode(model_name=model_name, device=device)


def create_argument_parser():
    """Create and return the argument parser for the demo script."""
    parser = argparse.ArgumentParser(
        description="Demonstrate OptimizablePromptEmbeddings"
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
    """Run a demonstration of OptimizablePromptEmbeddings."""
    # Parse command line arguments
    parser = create_argument_parser()
    args = parser.parse_args()

    # Check for conflicting arguments
    if args.use_real_model and args.use_dummy:
        print("Error: Cannot specify both --use-real-model and --use-dummy")
        return 1

    print("Demonstration of OptimizablePromptEmbeddings")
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
            model_name,
            tokenizer,
            target_text,
            device,
            args.learning_rate,
            args.num_steps,
            args.verbose,
        )

        print(f"\nlosses: {losses}")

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

    # Demonstrate argmax decoding (only for real models)
    if args.use_real_model:
        optimized_decoded = argmax_decode_activations(
            optimized_activations, model_name, device
        )
    else:
        optimized_decoded = None

    # New step: Feed argmax decoded text back through the model
    print("\n8. Feeding argmax decoded text back through the model")

    if args.use_real_model and model is not None and optimized_decoded is not None:
        print("\nProcessing argmax decoded text through the model...")

        # Tokenize the argmax decoded text
        optimized_inputs = tokenizer(optimized_decoded, return_tensors="pt").to(device)
        optimized_input_ids = optimized_inputs["input_ids"]

        # Run the model on the argmax decoded text
        with torch.no_grad():

            # Generate some continuation from the decoded optimized text
            print("\nGenerating continuation from argmax decoded text...")
            generated = model.generate(
                input_ids=optimized_input_ids,
                attention_mask=optimized_inputs["attention_mask"],
                max_length=optimized_input_ids.shape[1] + 20,
                do_sample=True,
                top_p=0.9,
                temperature=0.7,
                pad_token_id=tokenizer.pad_token_id,
            )

            continuation = tokenizer.decode(
                generated[0][optimized_input_ids.shape[1] :], skip_special_tokens=True
            )
            print(f"Continuation: '{continuation}'")

    elif args.use_dummy:
        print(
            "\nUsing dummy model - feeding argmax decoded text back would work similarly with a real model"
        )
        print(
            "This step helps verify how well the argmax decoding preserves the original semantics."
        )

    # Save the optimized activations
    optimized_save_path = os.path.join(CACHE_DIR, "demo_optimized_activations.pt")
    print(f"\n9. Saving optimized activations to {optimized_save_path}")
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
