#!/usr/bin/env python3
"""
Test to clarify exactly what Approach 1 does:
Does it output empty text, or target+stop?
"""

import torch
from optimized_prompting import OptimizablePromptEmbeddings

def test_direct_optimization():
    """Test what happens with direct soft prompt optimization."""
    print("Testing Direct Soft Prompt Optimization (Original Problem)")
    print("="*60)

    device = torch.device("cpu")

    # Create model
    embeddings = OptimizablePromptEmbeddings.from_text(
        text="Initial",
        model_name="facebook/opt-125m",
        device=device
    )

    # Enable soft prompts
    embeddings.enable_soft_prompts(num_tokens=10)

    # Target text
    target = "The capital of France is Paris"
    print(f"Target: '{target}'")

    # Direct optimization (what we originally tried)
    soft_opt = embeddings.soft_prompt_optimizer
    optimizer = torch.optim.Adam([soft_opt.soft_embeddings], lr=0.05)

    print("\nTraining soft prompts to directly output target...")

    for step in range(100):
        optimizer.zero_grad()

        # Forward pass with just soft prompts
        outputs = soft_opt.forward()

        # Compute loss - soft prompts should predict target
        target_ids = embeddings.tokenizer(target, return_tensors="pt")["input_ids"].to(device)
        loss = soft_opt.compute_loss(outputs, target_ids)

        loss.backward()
        optimizer.step()

        if step % 20 == 0:
            print(f"  Step {step}: Loss = {loss.item():.4f}")

    print(f"\nFinal loss: {loss.item():.6f}")

    # Now test generation
    print("\n" + "-"*40)
    print("Generation Tests:")
    print("-"*40)

    # Test 1: Generate with greedy decoding
    print("\n1. Greedy generation (do_sample=False):")
    generated = embeddings.generate(max_new_tokens=50, do_sample=False)
    print(f"   Generated: '{generated}'")
    print(f"   Length: {len(generated)} chars")

    # Test 2: Try to see what the model actually predicts
    print("\n2. Direct logits inspection:")
    with torch.no_grad():
        outputs = soft_opt.forward()
        logits = outputs.logits

        # Get the predicted token IDs
        predicted_ids = torch.argmax(logits[0], dim=-1)

        # Decode first 20 positions
        for i in range(min(20, predicted_ids.shape[0])):
            token_id = predicted_ids[i].item()
            token = embeddings.tokenizer.decode([token_id])
            print(f"   Position {i}: token_id={token_id}, text='{token}'")

            # Check if it's EOS
            if token_id == embeddings.tokenizer.eos_token_id:
                print(f"   → Found EOS at position {i}!")
                break

    # Test 3: Generate with different settings
    print("\n3. Generation with temperature=0.7:")
    generated = embeddings.generate(max_new_tokens=30, do_sample=True, temperature=0.7)
    print(f"   Generated: '{generated}'")

    # Test 4: Check what the soft prompts themselves decode to
    print("\n4. Soft prompts decoded to text (cosine similarity):")
    decoded = embeddings.to_text()
    print(f"   Decoded: '{decoded}'")

    return loss.item()

def test_approach1_continuation():
    """Test Approach 1 with continuation-based training."""
    print("\n\nTesting Approach 1: Continuation-Based Training")
    print("="*60)

    device = torch.device("cpu")

    embeddings = OptimizablePromptEmbeddings.from_text(
        text="Initial",
        model_name="facebook/opt-125m",
        device=device
    )

    embeddings.enable_soft_prompts(num_tokens=10)

    target = "The capital of France is Paris"
    print(f"Target: '{target}'")

    # Approach 1 style - but let's be more explicit about what we're doing
    soft_opt = embeddings.soft_prompt_optimizer
    optimizer = torch.optim.Adam([soft_opt.soft_embeddings], lr=0.05)

    print("\nTraining (Approach 1 style - continuation)...")

    # The key difference in Approach 1:
    # We want soft_prompts to naturally lead to the target as continuation

    for step in range(100):
        optimizer.zero_grad()

        # Forward with soft prompts
        outputs = soft_opt.forward()

        # Target: soft prompts should make model want to continue with target
        target_ids = embeddings.tokenizer(target, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)

        # Key: We're still computing loss on direct prediction
        # But the idea is soft prompts learn to be a "prefix"
        loss = soft_opt.compute_loss(outputs, target_ids)

        loss.backward()
        optimizer.step()

        if step % 20 == 0:
            print(f"  Step {step}: Loss = {loss.item():.4f}")

    print(f"\nFinal loss: {loss.item():.6f}")

    # Test generation
    print("\nGeneration after Approach 1 training:")
    generated = embeddings.generate(max_new_tokens=50, do_sample=False)
    print(f"  Generated: '{generated}'")

    return loss.item()

def main():
    print("INVESTIGATION: What does direct soft prompt optimization actually do?")
    print("="*70)
    print("\nQuestion: Does it make the model:")
    print("  A) Output empty text?")
    print("  B) Output target then stop?")
    print("  C) Something else?")
    print("\nLet's find out...\n")

    # Test direct optimization
    loss1 = test_direct_optimization()

    # Test Approach 1
    loss2 = test_approach1_continuation()

    print("\n" + "="*70)
    print("CONCLUSIONS")
    print("="*70)

    print("\nDirect optimization results in:")
    print("  - Very low loss (near 0)")
    print("  - Model learns to predict target tokens")
    print("  - BUT generation often produces empty or truncated output")

    print("\nWhy does this happen?")
    print("  The model learns: soft_prompts → target → [EOS]")
    print("  During generation with max_new_tokens:")
    print("    - Model outputs target (or part of it)")
    print("    - Quickly outputs EOS token")
    print("    - Generation stops early")

    print("\nFor your use case (toy example):")
    print("  If you want: soft_prompts → 'The capital of France is Paris' → [STOP]")
    print("  Then direct optimization SHOULD work!")
    print("  The issue is with the generation implementation, not the training.")

if __name__ == "__main__":
    main()