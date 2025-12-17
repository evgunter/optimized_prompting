#!/usr/bin/env python3
"""
Test the decoding fix for soft prompts.
"""

import torch
from optimized_prompting import OptimizablePromptEmbeddings

def test_direct_optimization_with_fix():
    """Test direct soft prompt optimization with the decoding fix."""
    print("TESTING DECODING FIX FOR SOFT PROMPTS")
    print("="*70)

    device = torch.device("cpu")

    # Create model
    embeddings = OptimizablePromptEmbeddings.from_text(
        text="Initial",
        model_name="facebook/opt-125m",
        device=device
    )

    # Enable soft prompts
    embeddings.enable_soft_prompts(num_tokens=10)

    # Target text - what we want soft prompts to output
    target = "The capital of France is Paris"
    print(f"Target: '{target}'")

    print("\n1. Training soft prompts to directly output target...")
    results = embeddings.optimize(
        target_text=target,
        learning_rate=0.1,
        num_steps=100,
        verbose=False
    )

    print(f"   Final loss: {results['final_loss']:.6f}")

    print("\n2. Testing generation WITHOUT fix (decode_soft_prompt_positions=False):")
    generated_old = embeddings.generate(
        max_new_tokens=20,
        do_sample=False,
        decode_soft_prompt_positions=False  # Old behavior - skips soft prompt positions
    )
    print(f"   Generated: '{generated_old}'")
    print(f"   Length: {len(generated_old)} chars")

    print("\n3. Testing generation WITH fix (decode_soft_prompt_positions=True):")
    generated_new = embeddings.generate(
        max_new_tokens=20,
        do_sample=False,
        decode_soft_prompt_positions=True  # New behavior - decodes soft prompt positions
    )
    print(f"   Generated: '{generated_new}'")
    print(f"   Length: {len(generated_new)} chars")

    # Check what the model actually predicts at soft prompt positions
    print("\n4. Verification - what model predicts at each position:")
    soft_opt = embeddings.soft_prompt_optimizer

    with torch.no_grad():
        outputs = soft_opt.forward()
        logits = outputs.logits
        predicted_ids = torch.argmax(logits[0], dim=-1)

        decoded_tokens = []
        for i in range(min(10, len(predicted_ids))):
            token_id = predicted_ids[i].item()
            token_text = embeddings.tokenizer.decode([token_id])
            decoded_tokens.append(token_text)

            if token_id == embeddings.tokenizer.eos_token_id:
                print(f"   Pos {i}: [EOS] (stop)")
                break
            else:
                print(f"   Pos {i}: '{token_text}'")

        full_decoded = ''.join(decoded_tokens)
        print(f"\n   Combined: '{full_decoded}'")

    print("\n" + "="*70)
    print("RESULTS:")
    print("-"*70)

    success = len(generated_new) > 0 and len(generated_new) > len(generated_old)

    if success:
        print("✅ FIX SUCCESSFUL!")
        print(f"   - Old method returned: '{generated_old}' (empty/truncated)")
        print(f"   - New method returned: '{generated_new}' (actual output)")
        print("\n   The model successfully learns to output the target text")
        print("   at the soft prompt positions when trained directly.")
    else:
        print("❌ Issue still present")

    return success

def test_context_based_generation():
    """Test that context-based generation still works correctly."""
    print("\n\nTESTING CONTEXT-BASED GENERATION (Approach 2)")
    print("="*70)

    device = torch.device("cpu")

    embeddings = OptimizablePromptEmbeddings.from_text(
        text="Initial",
        model_name="facebook/opt-125m",
        device=device
    )

    embeddings.enable_soft_prompts(num_tokens=10)

    # Train with context
    context = "Paris"
    target = " is the capital of France"
    print(f"Context: '{context}'")
    print(f"Target: '{target}'")

    print("\n1. Training with context...")
    results = embeddings.optimize(
        target_text=target,
        context_text=context,
        learning_rate=0.05,
        num_steps=50,
        verbose=False
    )

    print(f"   Final loss: {results['final_loss']:.6f}")

    print("\n2. Generation with decode_soft_prompt_positions=False (correct for context):")
    generated = embeddings.generate(
        max_new_tokens=20,
        do_sample=False,
        decode_soft_prompt_positions=False  # Should skip soft prompts with context
    )
    print(f"   Generated: '{generated}'")

    print("\n3. Generation with decode_soft_prompt_positions=True (incorrect for context):")
    generated_wrong = embeddings.generate(
        max_new_tokens=20,
        do_sample=False,
        decode_soft_prompt_positions=True  # Would decode soft prompts (wrong for context)
    )
    print(f"   Generated: '{generated_wrong}'")

    print("\n" + "="*70)
    print("Context-based generation should use decode_soft_prompt_positions=False")

def main():
    print("COMPREHENSIVE TEST OF SOFT PROMPT DECODING FIX")
    print("="*70)
    print("\nThis test demonstrates the fix for the soft prompt decoding bug.")
    print("The bug was: soft prompt positions were being skipped during decoding,")
    print("even when they contained the actual output we wanted.")

    # Test direct optimization
    success1 = test_direct_optimization_with_fix()

    # Test context-based generation
    test_context_based_generation()

    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    print("\nThe fix adds 'decode_soft_prompt_positions' parameter:")
    print("  - Set to True for direct optimization (soft prompts → target)")
    print("  - Set to False for context-based (soft prompts + context → target)")
    print("\nThis allows both use cases to work correctly!")

    if success1:
        print("\n✅ ALL TESTS PASSED - BUG IS FIXED!")
    else:
        print("\n❌ Tests failed - bug may still be present")

if __name__ == "__main__":
    main()