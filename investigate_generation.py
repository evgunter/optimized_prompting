#!/usr/bin/env python3
"""Investigate why soft prompt generation returns empty text."""

import torch
from optimized_prompting import OptimizablePromptEmbeddings

device = torch.device("cpu")

# Create and optimize
embeddings = OptimizablePromptEmbeddings.from_text(
    text="Test",
    model_name="facebook/opt-125m",
    device=device
)

embeddings.enable_soft_prompts(num_tokens=10)

# Optimize for a target
target = "Hello world"
print(f"Optimizing for: '{target}'")
results = embeddings.optimize(
    target_text=target,
    learning_rate=0.1,
    num_steps=50,
    verbose=False
)
print(f"Final loss: {results['final_loss']:.4f}")

# Check what the model predicts
soft_opt = embeddings.soft_prompt_optimizer
with torch.no_grad():
    # Forward pass
    outputs = soft_opt.forward()
    logits = outputs.logits

    print(f"\nLogits shape: {logits.shape}")

    # Check predictions at each position
    print("\nPredictions at each position:")
    for i in range(min(logits.shape[1], 15)):
        # Get top prediction
        top_id = torch.argmax(logits[0, i])
        token = embeddings.tokenizer.decode([top_id.item()])

        # Also check if it's EOS
        eos_prob = torch.softmax(logits[0, i], dim=-1)[embeddings.tokenizer.eos_token_id].item()

        print(f"  Pos {i:2d}: '{token}' (EOS prob: {eos_prob:.3f})")

    # Try generation with different settings
    print("\n--- Generation attempts ---")

    # 1. Default generation
    print("\n1. Default:")
    text = embeddings.generate(max_new_tokens=20)
    print(f"   Result: '{text}'")

    # 2. Force no EOS
    print("\n2. Forcing longer generation:")
    generated_ids = embeddings.model.generate(
        inputs_embeds=soft_opt.get_inputs_embeds(),
        max_new_tokens=20,
        do_sample=False,
        eos_token_id=99999,  # Invalid EOS to prevent stopping
        pad_token_id=1
    )
    text = embeddings.tokenizer.decode(generated_ids[0], skip_special_tokens=False)
    print(f"   Result: '{text}'")

    # 3. With continuation
    print("\n3. With continuation prompt:")
    cont_ids = embeddings.tokenizer.encode(" and then", add_special_tokens=False, return_tensors="pt").to(device)
    outputs_cont = soft_opt.forward(cont_ids)
    generated_ids = embeddings.model.generate(
        inputs_embeds=outputs_cont.hidden_states[-1],
        max_new_tokens=20,
        do_sample=False
    )
    text = embeddings.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    print(f"   Result: '{text}'")