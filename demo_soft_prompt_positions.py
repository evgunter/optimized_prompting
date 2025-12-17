#!/usr/bin/env python3
"""
Demonstration showing exactly what positions soft prompts occupy
and what gets generated where.
"""

import torch
from optimized_prompting import OptimizablePromptEmbeddings

def demonstrate_positions():
    """Show exactly what happens at each position."""
    print("SOFT PROMPTS POSITION DEMONSTRATION")
    print("="*70)

    device = torch.device("cpu")

    # Create model with soft prompts
    embeddings = OptimizablePromptEmbeddings.from_text(
        text="Initial",
        model_name="facebook/opt-125m",
        device=device
    )

    embeddings.enable_soft_prompts(num_tokens=10)

    print("\n1. SOFT PROMPTS ONLY (No Context)")
    print("-"*50)

    # Train quickly
    target = "The capital of France is Paris"
    embeddings.optimize(
        target_text=target,
        learning_rate=0.1,
        num_steps=50,
        verbose=False
    )

    soft_opt = embeddings.soft_prompt_optimizer

    print(f"Number of soft prompt positions: {soft_opt.num_tokens}")
    print(f"Target we trained for: '{target}'")

    # Get the raw predictions
    with torch.no_grad():
        # Input: soft embeddings at positions 0-9
        inputs = soft_opt.get_inputs_embeds()
        print(f"\nInput shape: {inputs.shape}")
        print(f"  → {inputs.shape[1]} positions of embeddings")

        # Forward pass
        outputs = embeddings.model(inputs_embeds=inputs)
        logits = outputs.logits

        print(f"\nOutput logits shape: {logits.shape}")
        print(f"  → Predictions for {logits.shape[1]} positions")

        # Decode predictions at each position
        predicted_ids = torch.argmax(logits[0], dim=-1)

        print("\nWhat the model predicts at each position:")
        print("Position | Predicted Token")
        print("-"*30)

        for i in range(min(15, len(predicted_ids))):
            token_id = predicted_ids[i].item()
            token_text = embeddings.tokenizer.decode([token_id])

            if token_id == embeddings.tokenizer.eos_token_id:
                print(f"  {i:2d}     | [EOS] (stop generation)")
                break
            else:
                print(f"  {i:2d}     | '{token_text}'")

    print("\n" + "="*70)
    print("\n2. SOFT PROMPTS + CONTEXT (Approach 2)")
    print("-"*50)

    # Create new embeddings for clarity
    embeddings2 = OptimizablePromptEmbeddings.from_text(
        text="Initial",
        model_name="facebook/opt-125m",
        device=device
    )

    embeddings2.enable_soft_prompts(num_tokens=10)

    # Train with context
    context = "Paris"
    target = " is the capital of France"

    embeddings2.optimize(
        target_text=target,
        context_text=context,
        learning_rate=0.05,
        num_steps=50,
        verbose=False
    )

    print(f"Soft prompts: 10 positions")
    print(f"Context: '{context}'")
    print(f"Target: '{target}'")

    soft_opt2 = embeddings2.soft_prompt_optimizer

    # Now with context
    context_ids = embeddings2.tokenizer(context, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)

    with torch.no_grad():
        # Input: soft embeddings + context tokens
        outputs = soft_opt2.forward(input_ids=context_ids)
        logits = outputs.logits

        print(f"\nInput: {soft_opt2.num_tokens} soft positions + {context_ids.shape[1]} context tokens")
        print(f"Output shape: {logits.shape}")

        predicted_ids = torch.argmax(logits[0], dim=-1)

        print("\nWhat the model predicts at each position:")
        print("Position | Type          | Predicted Token")
        print("-"*45)

        for i in range(min(20, len(predicted_ids))):
            token_id = predicted_ids[i].item()
            token_text = embeddings2.tokenizer.decode([token_id])

            if i < soft_opt2.num_tokens:
                pos_type = "Soft Prompt"
            else:
                pos_type = "Context    "

            if token_id == embeddings2.tokenizer.eos_token_id:
                print(f"  {i:2d}     | {pos_type} | [EOS]")
                break
            else:
                print(f"  {i:2d}     | {pos_type} | '{token_text}'")

    print("\n" + "="*70)
    print("\n3. THE KEY INSIGHT")
    print("-"*50)

    print("""
Without Context (Direct Training):
- Positions 0-9: Soft prompt embeddings (input)
- Positions 0-9: Model predictions (output) - SAME POSITIONS!
- generate() skips 0-9 thinking they're "input" → empty result

With Context (Approach 2):
- Positions 0-9: Soft prompt embeddings (input only)
- Positions 10+: Context tokens + predictions
- generate() skips 0-9 and decodes 10+ → works correctly

Your Use Case:
- You want soft prompts → "The capital of France is Paris" → stop
- Direct training achieves this perfectly!
- The model predictions at positions 0-9 ARE your desired output
- Just need to decode positions 0-9 instead of skipping them
""")

if __name__ == "__main__":
    demonstrate_positions()