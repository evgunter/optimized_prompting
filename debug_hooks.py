#!/usr/bin/env python3
"""Debug script to understand hook behavior."""

import torch
from optimized_prompting import OptimizablePromptEmbeddings

# Create activations
device = torch.device("cpu")
prompt = "Hello"

activations = OptimizablePromptEmbeddings.from_text(
    text=prompt,
    model_name="facebook/opt-125m",
    device=device
)

print(f"Number of activation layers: {len(activations.activations)}")
print(f"Number of model layers: {len(activations.model_adapter.get_layers())}")

# Check which parameters require grad
print("\nChecking gradient requirements:")
for i, param in enumerate(activations.activation_manager.get_all_activations()):
    print(f"Layer {i}: requires_grad={param.requires_grad}, shape={param.shape}")

# Try a single optimization step with detailed debugging
print("\n\nDoing single optimization step...")
target = "world"

# Manually create optimizer
optimizer = torch.optim.Adam(activations.activation_manager.get_all_activations(), lr=1.0)

# Store initial values
initial = [p.clone() for p in activations.activation_manager.get_all_activations()]

# Forward pass
outputs = activations.forward(torch.tensor([[]], dtype=torch.long, device=device))
print(f"Output logits shape: {outputs.logits.shape}")

# Compute simple loss on last token
target_tokens = activations.tokenizer(target, return_tensors="pt").input_ids.to(device)
loss = torch.nn.CrossEntropyLoss()(
    outputs.logits[:, -1, :],
    target_tokens[:, 0]
)
print(f"Loss: {loss.item():.4f}")

# Backward
loss.backward()

# Check gradients
print("\nGradients after backward:")
for i, param in enumerate(activations.activation_manager.get_all_activations()):
    if param.grad is not None:
        grad_norm = param.grad.norm().item()
        print(f"Layer {i}: grad_norm={grad_norm:.6f}")
    else:
        print(f"Layer {i}: NO GRADIENT")

# Step
optimizer.step()

# Check changes
print("\nChanges after optimizer step:")
for i, (init, param) in enumerate(zip(initial, activations.activation_manager.get_all_activations())):
    change = (param - init).abs().mean().item()
    print(f"Layer {i}: change={change:.6f}")