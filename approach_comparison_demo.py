#!/usr/bin/env python3
"""
Interactive demonstration of the differences between Approach 1 and Approach 2.
This shows exactly how each approach processes inputs and generates outputs.
"""

import torch
import torch.nn as nn
from optimized_prompting import OptimizablePromptEmbeddings

def visualize_approach1():
    """Demonstrate Approach 1: Continuation-based training."""
    print("\n" + "="*70)
    print("APPROACH 1: Continuation-Based Training")
    print("="*70)

    print("\n📖 Concept:")
    print("  Soft prompts are trained to naturally lead into the target text")
    print("  as a continuation. The model learns to 'continue' from soft prompts.")

    print("\n🔧 Training Process:")
    print("  1. Input: [soft_prompts] only")
    print("  2. Model generates continuation")
    print("  3. Loss: How well does continuation match target?")

    print("\n📊 Visual:")
    print("""
    Training:
    ┌─────────────────┐
    │  Soft Prompts   │ ──→ Model ──→ "The capital of France is Paris"
    │  (learnable)    │                          ↑
    └─────────────────┘                    Compare with target
                                                 ↓
                                              Loss ← Backprop

    Generation:
    ┌─────────────────┐
    │  Soft Prompts   │ ──→ Model ──→ "The capital of France is Paris
    │   (optimized)   │                 The capital of France is Paris..."
    └─────────────────┘                 (tends to repeat)
    """)

    # Actual implementation
    device = torch.device("cpu")
    embeddings = OptimizablePromptEmbeddings.from_text(
        text="Test",
        model_name="facebook/opt-125m",
        device=device
    )
    embeddings.enable_soft_prompts(num_tokens=10)

    print("\n🧪 Actual Test:")
    print("  Target: 'The capital of France is Paris'")

    # Simulate Approach 1 training
    target = "The capital of France is Paris"
    soft_opt = embeddings.soft_prompt_optimizer

    # Direct optimization (original style - problematic)
    optimizer = torch.optim.Adam([soft_opt.soft_embeddings], lr=0.01)

    print("\n  Training soft prompts directly...")
    for step in range(30):
        optimizer.zero_grad()
        outputs = soft_opt.forward()

        target_ids = embeddings.tokenizer(target, return_tensors="pt")["input_ids"].to(device)
        loss = soft_opt.compute_loss(outputs, target_ids)

        loss.backward()
        optimizer.step()

        if step % 10 == 0:
            print(f"    Step {step}: Loss = {loss.item():.4f}")

    # Test generation
    generated = embeddings.generate(max_new_tokens=20, do_sample=False)
    print(f"\n  Generated: '{generated}'")

    print("\n⚠️  Issue: Model learns to immediately output target then stop")
    print("  Result: Repetitive or truncated generation")

def visualize_approach2():
    """Demonstrate Approach 2: Context-based training."""
    print("\n" + "="*70)
    print("APPROACH 2: Context-Based Training (WINNER)")
    print("="*70)

    print("\n📖 Concept:")
    print("  Soft prompts work together with explicit context text.")
    print("  The combination should predict the target.")

    print("\n🔧 Training Process:")
    print("  1. Input: [soft_prompts] + 'context text'")
    print("  2. Model processes combined input")
    print("  3. Loss: How well does context portion predict target?")

    print("\n📊 Visual:")
    print("""
    Training:
    ┌─────────────────┐ ┌──────────────┐
    │  Soft Prompts   │+│   "Paris"    │ ──→ Model ──→ "is the capital of France"
    │  (learnable)    │ │   (context)  │                          ↑
    └─────────────────┘ └──────────────┘                   Compare with target
            ↓                                                    ↓
       Only these                                            Loss ← Backprop
       get updated

    Generation with different contexts:
    ┌─────────────────┐ ┌──────────────┐
    │  Soft Prompts   │+│   "London"   │ ──→ Model ──→ "is the capital of England"
    │   (same)        │ │              │
    └─────────────────┘ └──────────────┘

    ┌─────────────────┐ ┌──────────────┐
    │  Soft Prompts   │+│   "Tokyo"    │ ──→ Model ──→ "is the capital of Japan"
    │   (same)        │ │              │
    └─────────────────┘ └──────────────┘
    """)

    # Actual implementation
    device = torch.device("cpu")
    embeddings = OptimizablePromptEmbeddings.from_text(
        text="Test",
        model_name="facebook/opt-125m",
        device=device
    )
    embeddings.enable_soft_prompts(num_tokens=10)

    print("\n🧪 Actual Test:")
    print("  Context: 'Paris'")
    print("  Target: 'is the capital of France'")

    # Use the improved optimize method with context
    results = embeddings.optimize(
        target_text="is the capital of France",
        context_text="Paris",
        learning_rate=0.05,
        num_steps=30,
        verbose=False
    )

    print("\n  Training with context...")
    for i in [0, 10, 20, 29]:
        print(f"    Step {i}: Loss = {results['losses'][i]:.4f}")

    print("\n  Testing with different contexts:")

    # Test with multiple contexts
    test_contexts = [
        ("Paris", "France"),
        ("London", "England"),
        ("Berlin", "Germany"),
        ("Rome", "Italy")
    ]

    soft_opt = embeddings.soft_prompt_optimizer
    for city, expected_country in test_contexts:
        context_ids = embeddings.tokenizer(
            city, add_special_tokens=False, return_tensors="pt"
        )["input_ids"].to(device)

        outputs = soft_opt.forward(input_ids=context_ids)

        generated_ids = embeddings.model.generate(
            inputs_embeds=outputs.hidden_states[-1],
            max_new_tokens=8,
            do_sample=False,
            pad_token_id=1
        )

        if generated_ids.shape[1] > soft_opt.num_tokens:
            text = embeddings.tokenizer.decode(
                generated_ids[0][soft_opt.num_tokens:],
                skip_special_tokens=True
            )
        else:
            text = "[empty]"

        print(f"    '{city}' → '{text}'")

    print("\n✅ Advantage: Soft prompts learn general patterns, not specific outputs")

def compare_attention_patterns():
    """Show how soft prompts influence processing through attention."""
    print("\n" + "="*70)
    print("ATTENTION MECHANISM: How Soft Prompts Influence Context")
    print("="*70)

    print("\n🧠 In Transformer Attention:")
    print("""
    Standard Attention:
    ┌──────────────────────────────────────┐
    │  Query (from context) × Keys (all)   │
    │           ↓                          │
    │   Attention Weights                  │
    │           ↓                          │
    │   Weighted sum of Values             │
    └──────────────────────────────────────┘

    With Soft Prompts (Approach 2):
    ┌──────────────────────────────────────────────┐
    │  Context positions can attend to:            │
    │                                              │
    │  Position 0-9:   [Soft Prompt Embeddings]   │
    │                   ↑                          │
    │            Learned to provide                │
    │            useful K,V pairs                  │
    │                                              │
    │  Position 10-13: "The capital of"           │
    │                   ↑                          │
    │              Normal context                  │
    └──────────────────────────────────────────────┘

    Result: Soft prompts inject information that guides
            how context is processed and what it generates
    """)

    print("\n📝 Key Insight:")
    print("  - Soft prompts don't just prepend text")
    print("  - They modify attention patterns throughout the model")
    print("  - They can 'program' the model to process context differently")
    print("  - This is why context-based training is more powerful")

def show_gradient_flow():
    """Demonstrate gradient flow differences."""
    print("\n" + "="*70)
    print("GRADIENT FLOW COMPARISON")
    print("="*70)

    print("\n🔄 Approach 1 Gradient Flow:")
    print("""
    Loss ← CrossEntropy(generated, target)
      ↓
    LM Head
      ↓
    Last Hidden Layer
      ↓
    Soft Embeddings

    Issue: Gradient directly optimizes for outputting target
           → Learns to output target then stop
    """)

    print("\n🔄 Approach 2 Gradient Flow:")
    print("""
    Loss ← CrossEntropy(context_output, target)
      ↓
    LM Head (at context positions)
      ↓
    Attention Layers (context attending to soft prompts)
      ↓
    Cross-attention between context and soft prompts
      ↓
    Soft Embeddings

    Advantage: Gradient optimizes soft prompts to be good context
              → Learns useful representations, not just memorization
    """)

def main():
    """Run all demonstrations."""
    print("\n" + "="*70)
    print(" DETAILED COMPARISON: APPROACH 1 vs APPROACH 2")
    print("="*70)
    print("\nThis demo shows exactly how each approach works internally")

    # Run demonstrations
    visualize_approach1()
    visualize_approach2()
    compare_attention_patterns()
    show_gradient_flow()

    print("\n" + "="*70)
    print(" SUMMARY")
    print("="*70)
    print("\n🏆 Why Approach 2 (Context-Based) Wins:")
    print("  1. More flexible - works with different contexts")
    print("  2. Better gradient signal - optimizes for useful representations")
    print("  3. Prevents memorization - must learn patterns, not just output")
    print("  4. Natural interface - matches how prompts are typically used")
    print("  5. Leverages attention - soft prompts guide context processing")

    print("\n💡 Recommendation:")
    print("  Always use Approach 2 (context-based) for production systems")
    print("  Format: soft_prompts + context → target")

if __name__ == "__main__":
    main()