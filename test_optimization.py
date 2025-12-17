#!/usr/bin/env python3
"""Test script to diagnose optimization issues."""

import torch
from optimized_prompting import OptimizablePromptEmbeddings

# Create activations
print("Creating activations...")
device = torch.device("cpu")
prompt = "The capital of France is"
target = "Paris"

# Create from text
activations = OptimizablePromptEmbeddings.from_text(
    text=prompt,
    model_name="facebook/opt-125m",
    device=device
)

print(f"Initial activations shape: {activations.activations[0].shape}")

# Store initial values
initial_values = []
for i, act in enumerate(activations.activations):
    initial_values.append(act.clone().detach())
    print(f"Layer {i} initial mean: {act.mean().item():.6f}")

# Optimize directly (not a clone)
print("\nOptimizing...")
results = activations.optimize(
    target_text=target,
    learning_rate=0.1,  # Higher learning rate for testing
    num_steps=5,
    verbose=True
)

print("\nAfter optimization:")
for i, act in enumerate(activations.activations):
    diff = torch.mean(torch.abs(act - initial_values[i])).item()
    print(f"Layer {i} change: {diff:.6f}, new mean: {act.mean().item():.6f}")

# Test generation
print("\nGenerating text:")
try:
    generated = activations.generate(max_new_tokens=10)
    print(f"Generated: '{generated}'")
except Exception as e:
    print(f"Generation error: {e}")

# Test decoding
print("\nDecoding:")
decoded = activations.to_text(method="cosine")
print(f"Decoded: '{decoded}'")