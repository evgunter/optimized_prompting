#!/usr/bin/env python3
"""
Comprehensive test suite for optimized prompting system.
This tests all major functionality and documents what works and what doesn't.
"""

import torch
import numpy as np
from optimized_prompting import OptimizablePromptEmbeddings, PromptOptimizationConfig
import time

def print_section(title):
    """Print a formatted section header."""
    print(f"\n{'='*60}")
    print(f" {title}")
    print('='*60)

def test_soft_prompt_optimization():
    """Test soft prompt optimization with full input replacement."""
    print_section("TEST 1: Soft Prompt Optimization (Full Replacement)")

    device = torch.device("cpu")

    # Create model
    print("Creating model...")
    embeddings = OptimizablePromptEmbeddings.from_text(
        text="Initial text (will be replaced)",
        model_name="facebook/opt-125m",
        device=device
    )

    # Enable soft prompts
    print("Enabling soft prompts (20 tokens)...")
    embeddings.enable_soft_prompts(num_tokens=20)

    # Store initial embeddings
    initial_embeds = embeddings.soft_prompt_optimizer.get_soft_embeddings()
    print(f"Initial soft embeddings shape: {initial_embeds.shape}")
    print(f"Initial mean: {initial_embeds.mean().item():.6f}")

    # Optimize
    target = "The capital of France is Paris"
    print(f"\nOptimizing towards: '{target}'")

    start_time = time.time()
    results = embeddings.optimize(
        target_text=target,
        learning_rate=0.1,
        num_steps=100,
        verbose=False
    )
    opt_time = time.time() - start_time

    print(f"Optimization completed in {opt_time:.2f}s")
    print(f"Loss trajectory: {results['losses'][0]:.4f} → {results['final_loss']:.4f}")

    # Check if embeddings changed
    final_embeds = embeddings.soft_prompt_optimizer.get_soft_embeddings()
    change = (final_embeds - initial_embeds).abs().mean().item()
    print(f"Mean absolute change in embeddings: {change:.6f}")

    # Test generation
    print("\nTesting generation:")
    generated = embeddings.generate(max_new_tokens=20, do_sample=False)
    print(f"Generated (greedy): '{generated}'")

    generated = embeddings.generate(max_new_tokens=20, do_sample=True, temperature=0.7)
    print(f"Generated (sampling): '{generated}'")

    # Test decoding
    decoded = embeddings.to_text()
    print(f"Decoded soft prompts: '{decoded}'")

    # Check what the soft prompts predict directly
    print("\nDirect predictions from soft prompts:")
    soft_opt = embeddings.soft_prompt_optimizer
    with torch.no_grad():
        outputs = soft_opt.forward()
        logits = outputs.logits

        # Check first 5 positions
        for i in range(min(5, logits.shape[1])):
            probs = torch.softmax(logits[0, i], dim=-1)
            top_prob, top_id = torch.max(probs, dim=-1)
            token = embeddings.tokenizer.decode([top_id.item()])
            print(f"  Position {i}: '{token}' (prob: {top_prob.item():.3f})")

    return {
        'initial_loss': results['losses'][0],
        'final_loss': results['final_loss'],
        'embedding_change': change,
        'optimization_time': opt_time,
        'success': results['final_loss'] < 1.0
    }

def test_hook_based_optimization():
    """Test traditional hook-based optimization."""
    print_section("TEST 2: Hook-Based Optimization")

    device = torch.device("cpu")

    # Create model with initial text
    initial_text = "The weather today is"
    print(f"Initial prompt: '{initial_text}'")

    embeddings = OptimizablePromptEmbeddings.from_text(
        text=initial_text,
        model_name="facebook/opt-125m",
        device=device
    )

    # Store initial activations
    initial_acts = [act.clone().detach() for act in embeddings.activations]

    # Optimize using hooks (default mode)
    target = "sunny and warm"
    print(f"Target: '{target}'")

    start_time = time.time()
    results = embeddings.optimize(
        target_text=target,
        learning_rate=0.1,
        num_steps=50,
        verbose=False
    )
    opt_time = time.time() - start_time

    print(f"Optimization completed in {opt_time:.2f}s")
    print(f"Loss trajectory: {results['losses'][0]:.4f} → {results['final_loss']:.4f}")

    # Check which layers changed
    print("\nLayer-wise changes:")
    total_change = 0
    for i, (init, final) in enumerate(zip(initial_acts, embeddings.activations)):
        change = (final - init).abs().mean().item()
        total_change += change
        if change > 0.0001:
            print(f"  Layer {i}: {change:.6f} (CHANGED)")
        else:
            print(f"  Layer {i}: {change:.6f}")

    # Test generation
    print("\nTesting generation:")
    try:
        generated = embeddings.generate(max_new_tokens=20, do_sample=False)
        print(f"Generated: '{generated}'")
    except Exception as e:
        print(f"Generation failed: {e}")

    # Test decoding
    decoded = embeddings.to_text(method="cosine")
    print(f"Decoded (cosine): '{decoded}'")

    return {
        'initial_loss': results['losses'][0],
        'final_loss': results['final_loss'],
        'total_activation_change': total_change,
        'optimization_time': opt_time,
        'success': total_change > 0.01  # Did activations actually change?
    }

def test_text_decoding():
    """Test various text decoding methods."""
    print_section("TEST 3: Text Decoding Methods")

    device = torch.device("cpu")

    # Test text that should be easily recoverable
    test_text = "Hello world"
    print(f"Original text: '{test_text}'")

    embeddings = OptimizablePromptEmbeddings.from_text(
        text=test_text,
        model_name="facebook/opt-125m",
        device=device
    )

    # Test cosine decoding
    decoded_cosine = embeddings.to_text(method="cosine")
    print(f"Cosine decoded: '{decoded_cosine}'")
    match_cosine = decoded_cosine.strip() == test_text.strip()

    # Test argmax decoding (if available)
    try:
        decoded_argmax = embeddings.to_text(method="argmax")
        print(f"Argmax decoded: '{decoded_argmax}'")
        match_argmax = decoded_argmax.strip() == test_text.strip()
    except:
        print("Argmax decoding not available")
        match_argmax = False

    # Test after optimization
    print("\nAfter optimization:")
    results = embeddings.optimize(
        target_text="Goodbye",
        learning_rate=0.01,
        num_steps=20,
        verbose=False
    )

    decoded_after = embeddings.to_text(method="cosine")
    print(f"Decoded after optimization: '{decoded_after}'")
    changed = decoded_after != decoded_cosine

    return {
        'cosine_match': match_cosine,
        'argmax_match': match_argmax,
        'decoding_changed_after_opt': changed
    }

def test_generation_quality():
    """Test generation quality with different settings."""
    print_section("TEST 4: Generation Quality")

    device = torch.device("cpu")

    # Create a well-defined prompt
    prompt = "The most important invention in human history was"
    print(f"Prompt: '{prompt}'")

    embeddings = OptimizablePromptEmbeddings.from_text(
        text=prompt,
        model_name="facebook/opt-125m",
        device=device
    )

    # Test different generation settings
    generations = {}

    # 1. Baseline generation (no optimization)
    print("\n1. Baseline generation (no optimization):")
    gen = embeddings.generate(max_new_tokens=30, do_sample=False)
    print(f"   '{gen}'")
    generations['baseline'] = gen

    # 2. After soft prompt optimization
    print("\n2. After soft prompt optimization:")
    embeddings.enable_soft_prompts(num_tokens=10)
    embeddings.optimize(
        target_text="the printing press because it spread knowledge",
        learning_rate=0.05,
        num_steps=50,
        verbose=False
    )
    gen = embeddings.generate(max_new_tokens=30, do_sample=False)
    print(f"   '{gen}'")
    generations['soft_prompt'] = gen

    # 3. Test with different temperatures
    print("\n3. Temperature variations (soft prompt):")
    for temp in [0.5, 0.7, 1.0]:
        gen = embeddings.generate(max_new_tokens=20, temperature=temp, do_sample=True)
        print(f"   T={temp}: '{gen}'")
        generations[f'temp_{temp}'] = gen

    return generations

def test_save_load():
    """Test saving and loading of optimized prompts."""
    print_section("TEST 5: Save/Load Functionality")

    device = torch.device("cpu")

    # Create and optimize
    embeddings = OptimizablePromptEmbeddings.from_text(
        text="Test",
        model_name="facebook/opt-125m",
        device=device
    )

    embeddings.enable_soft_prompts(num_tokens=5)
    embeddings.optimize(
        target_text="Success",
        learning_rate=0.1,
        num_steps=20,
        verbose=False
    )

    # Generate before saving
    gen_before = embeddings.generate(max_new_tokens=10, do_sample=False)
    print(f"Generation before save: '{gen_before}'")

    # Save
    save_path = "/tmp/test_embeddings.pt"
    embeddings.save(save_path)
    print(f"Saved to {save_path}")

    # Load
    loaded = OptimizablePromptEmbeddings.load(save_path, device=device)
    print("Loaded successfully")

    # Test if loaded version works
    try:
        gen_after = loaded.generate(max_new_tokens=10, do_sample=False)
        print(f"Generation after load: '{gen_after}'")
        match = gen_before == gen_after
    except:
        print("Generation after load failed")
        match = False

    return {'save_load_match': match}

def test_gradient_flow():
    """Test that gradients flow properly in soft prompts."""
    print_section("TEST 6: Gradient Flow Analysis")

    device = torch.device("cpu")

    # Create model with soft prompts
    embeddings = OptimizablePromptEmbeddings.from_text(
        text="Test",
        model_name="facebook/opt-125m",
        device=device
    )
    embeddings.enable_soft_prompts(num_tokens=5)

    # Manual gradient check
    soft_opt = embeddings.soft_prompt_optimizer
    optimizer = torch.optim.SGD([soft_opt.soft_embeddings], lr=1.0)

    # Store initial
    initial = soft_opt.soft_embeddings.clone()

    # Forward pass
    outputs = soft_opt.forward()
    target_ids = embeddings.tokenizer("test", return_tensors="pt").input_ids.to(device)
    loss = soft_opt.compute_loss(outputs, target_ids)

    # Backward
    loss.backward()

    # Check gradient
    has_gradient = soft_opt.soft_embeddings.grad is not None
    if has_gradient:
        grad_norm = soft_opt.soft_embeddings.grad.norm().item()
        grad_mean = soft_opt.soft_embeddings.grad.mean().item()
        print(f"Gradient norm: {grad_norm:.6f}")
        print(f"Gradient mean: {grad_mean:.6f}")
    else:
        grad_norm = 0
        grad_mean = 0
        print("NO GRADIENT!")

    # Step
    optimizer.step()

    # Check change
    change = (soft_opt.soft_embeddings - initial).abs().mean().item()
    print(f"Parameter change after step: {change:.6f}")

    return {
        'has_gradient': has_gradient,
        'gradient_norm': grad_norm,
        'parameter_change': change
    }

def main():
    """Run all tests and compile results."""
    print("\n" + "="*60)
    print(" COMPREHENSIVE TEST SUITE FOR OPTIMIZED PROMPTING")
    print("="*60)

    all_results = {}

    # Run all tests
    try:
        all_results['soft_prompt'] = test_soft_prompt_optimization()
    except Exception as e:
        print(f"Soft prompt test failed: {e}")
        all_results['soft_prompt'] = {'success': False, 'error': str(e)}

    try:
        all_results['hook_based'] = test_hook_based_optimization()
    except Exception as e:
        print(f"Hook-based test failed: {e}")
        all_results['hook_based'] = {'success': False, 'error': str(e)}

    try:
        all_results['decoding'] = test_text_decoding()
    except Exception as e:
        print(f"Decoding test failed: {e}")
        all_results['decoding'] = {'success': False, 'error': str(e)}

    try:
        all_results['generation'] = test_generation_quality()
    except Exception as e:
        print(f"Generation test failed: {e}")
        all_results['generation'] = {'success': False, 'error': str(e)}

    try:
        all_results['save_load'] = test_save_load()
    except Exception as e:
        print(f"Save/load test failed: {e}")
        all_results['save_load'] = {'success': False, 'error': str(e)}

    try:
        all_results['gradient_flow'] = test_gradient_flow()
    except Exception as e:
        print(f"Gradient flow test failed: {e}")
        all_results['gradient_flow'] = {'success': False, 'error': str(e)}

    # Print summary
    print_section("SUMMARY OF RESULTS")

    print("\n✅ WORKING FEATURES:")
    if all_results.get('soft_prompt', {}).get('success'):
        print("  • Soft prompt optimization (full input replacement)")
        print(f"    - Loss reduction: {all_results['soft_prompt']['initial_loss']:.2f} → {all_results['soft_prompt']['final_loss']:.4f}")
        print(f"    - Embedding change: {all_results['soft_prompt']['embedding_change']:.6f}")

    if all_results.get('gradient_flow', {}).get('has_gradient'):
        print("  • Gradient flow in soft prompts")
        print(f"    - Gradient norm: {all_results['gradient_flow']['gradient_norm']:.4f}")

    if all_results.get('decoding', {}).get('cosine_match'):
        print("  • Cosine similarity text decoding")

    if all_results.get('save_load', {}).get('save_load_match'):
        print("  • Save/load functionality")

    print("\n⚠️  PARTIALLY WORKING:")
    if all_results.get('hook_based', {}).get('final_loss', 999) < 10:
        print("  • Hook-based optimization (only last layer updates)")
        if 'total_activation_change' in all_results.get('hook_based', {}):
            print(f"    - Total activation change: {all_results['hook_based']['total_activation_change']:.6f}")

    print("\n❌ NOT WORKING:")
    if not all_results.get('hook_based', {}).get('success'):
        print("  • Hook-based gradient flow to all layers")

    if not all_results.get('decoding', {}).get('argmax_match'):
        print("  • Argmax text decoding accuracy")

    print("\n" + "="*60)
    print(" Test suite completed")
    print("="*60)

    return all_results

if __name__ == "__main__":
    results = main()