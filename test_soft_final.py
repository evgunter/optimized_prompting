#!/usr/bin/env python3
"""Final test of soft prompt optimization."""

import torch
from optimized_prompting import OptimizablePromptEmbeddings

device = torch.device("cpu")

# Create and optimize
print("Creating model...")
embeddings = OptimizablePromptEmbeddings.from_text(
    text="Question:",
    model_name="facebook/opt-125m",
    device=device
)

embeddings.enable_soft_prompts(num_tokens=10)

# Optimize
print("Optimizing soft prompts...")
results = embeddings.optimize(
    target_text="The capital of France is Paris",
    learning_rate=0.05,
    num_steps=50,
    verbose=False
)

print(f"Final loss: {results['final_loss']:.4f}")

# Try different generation approaches
print("\n--- Generation Tests ---")

# Test 1: Direct generation
print("\n1. Standard generation:")
text = embeddings.generate(max_new_tokens=20, temperature=0.7)
print(f"   Result: '{text}'")

# Test 2: Greedy decoding
print("\n2. Greedy generation:")
text = embeddings.generate(max_new_tokens=20, do_sample=False)
print(f"   Result: '{text}'")

# Test 3: Manual check of what soft prompts predict
print("\n3. What do soft prompts predict?")
soft_opt = embeddings.soft_prompt_optimizer
with torch.no_grad():
    outputs = soft_opt.forward()
    logits = outputs.logits

    # Check predictions at each position
    for i in range(min(5, logits.shape[1])):
        probs = torch.softmax(logits[0, i], dim=-1)
        top_prob, top_id = torch.max(probs, dim=-1)
        token = embeddings.tokenizer.decode([top_id.item()])
        print(f"   Position {i}: '{token}' (prob: {top_prob.item():.3f})")

# Test 4: Decode soft prompts
print("\n4. Decoded soft prompts:")
decoded = embeddings.to_text()
print(f"   Result: '{decoded}'")