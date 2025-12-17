#!/usr/bin/env python3
"""Test soft prompt optimization."""

import torch
from optimized_prompting import OptimizablePromptEmbeddings

def test_soft_prompts():
    # Setup
    device = torch.device("cpu")
    prompt = "The capital of France is"
    target = "Paris"

    # Create embeddings from text
    print("Creating model and soft prompts...")
    embeddings = OptimizablePromptEmbeddings.from_text(
        text=prompt,
        model_name="facebook/opt-125m",
        device=device
    )

    # Enable soft prompts
    print("Enabling soft prompts...")
    embeddings.enable_soft_prompts(num_tokens=10)

    # Check initial soft embeddings
    if embeddings.soft_prompt_optimizer:
        soft_embeds = embeddings.soft_prompt_optimizer.get_soft_embeddings()
        print(f"Soft prompt shape: {soft_embeds.shape}")
        print(f"Soft prompt mean: {soft_embeds.mean().item():.6f}")

    # Optimize
    print(f"\nOptimizing towards target: '{target}'")
    results = embeddings.optimize(
        target_text=target,
        learning_rate=0.1,
        num_steps=10,
        verbose=True
    )

    # Check if soft embeddings changed
    if embeddings.soft_prompt_optimizer:
        new_soft_embeds = embeddings.soft_prompt_optimizer.get_soft_embeddings()
        change = (new_soft_embeds - soft_embeds).abs().mean().item()
        print(f"\nSoft prompt change: {change:.6f}")
        print(f"New soft prompt mean: {new_soft_embeds.mean().item():.6f}")

    # Try to decode
    print("\nDecoding soft prompts:")
    decoded = embeddings.to_text()
    print(f"Decoded: '{decoded}'")

    # Generate
    print("\nGenerating with optimized soft prompts:")
    generated = embeddings.generate(max_new_tokens=20)
    print(f"Generated: '{generated}'")

    # Check if we're getting proper gradient flow
    print("\n\nChecking gradient flow with soft prompts:")

    # Reset for gradient check
    embeddings2 = OptimizablePromptEmbeddings.from_text(
        text="Test",
        model_name="facebook/opt-125m",
        device=device
    )
    embeddings2.enable_soft_prompts(num_tokens=5)

    # Single optimization step with gradient checking
    soft_opt = embeddings2.soft_prompt_optimizer
    optimizer = torch.optim.SGD([soft_opt.soft_embeddings], lr=1.0)

    # Store initial
    initial = soft_opt.soft_embeddings.clone()

    # Forward
    outputs = soft_opt.forward()
    target_ids = embeddings2.tokenizer("hello", return_tensors="pt").input_ids.to(device)
    loss = soft_opt.compute_loss(outputs, target_ids)

    print(f"Loss: {loss.item():.4f}")

    # Backward
    loss.backward()

    # Check gradient
    if soft_opt.soft_embeddings.grad is not None:
        grad_norm = soft_opt.soft_embeddings.grad.norm().item()
        print(f"Gradient norm: {grad_norm:.6f}")
        print(f"Gradient shape: {soft_opt.soft_embeddings.grad.shape}")
    else:
        print("NO GRADIENT!")

    # Step
    optimizer.step()

    # Check change
    change = (soft_opt.soft_embeddings - initial).abs().mean().item()
    print(f"Parameter change after step: {change:.6f}")

if __name__ == "__main__":
    test_soft_prompts()