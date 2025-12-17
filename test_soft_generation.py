#!/usr/bin/env python3
"""Debug soft prompt generation."""

import torch
from optimized_prompting import OptimizablePromptEmbeddings

device = torch.device("cpu")

# Create and optimize
embeddings = OptimizablePromptEmbeddings.from_text(
    text="Test prompt",
    model_name="facebook/opt-125m",
    device=device
)

embeddings.enable_soft_prompts(num_tokens=5)

# Check tokenizer settings
print(f"EOS token ID: {embeddings.tokenizer.eos_token_id}")
print(f"PAD token ID: {embeddings.tokenizer.pad_token_id}")
print(f"BOS token ID: {embeddings.tokenizer.bos_token_id}")

# Optimize
print("\nOptimizing towards 'hello world'...")
results = embeddings.optimize(
    target_text="hello world",
    learning_rate=0.1,
    num_steps=5,
    verbose=True
)

# Try generation manually
print("\nDirect generation test:")
soft_opt = embeddings.soft_prompt_optimizer
with torch.no_grad():
    inputs_embeds = soft_opt.get_inputs_embeds()
    print(f"Input embeds shape: {inputs_embeds.shape}")

    # Generate with explicit settings
    generated_ids = embeddings.model.generate(
        inputs_embeds=inputs_embeds,
        max_new_tokens=10,
        do_sample=False,  # Greedy for debugging
        pad_token_id=embeddings.tokenizer.eos_token_id,  # Use EOS as PAD
        eos_token_id=embeddings.tokenizer.eos_token_id,
    )

    print(f"Generated IDs shape: {generated_ids.shape}")
    print(f"Generated IDs: {generated_ids[0][:20]}")  # First 20 tokens

    # Decode all tokens
    full_text = embeddings.tokenizer.decode(generated_ids[0], skip_special_tokens=False)
    print(f"Full decoded (with special): '{full_text}'")

    # Decode without special
    text = embeddings.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    print(f"Decoded text: '{text}'")

    # Decode only after soft prompt length
    if generated_ids.shape[1] > soft_opt.num_tokens:
        continuation = embeddings.tokenizer.decode(
            generated_ids[0][soft_opt.num_tokens:],
            skip_special_tokens=True
        )
        print(f"Continuation only: '{continuation}'")