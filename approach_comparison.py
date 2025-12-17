#!/usr/bin/env python3
"""
Comparison of three approaches to fix soft prompt generation.
"""

import subprocess
import json
import sys

def run_approach(branch_name, script_name):
    """Run an approach script on a specific branch."""
    print(f"\n{'='*60}")
    print(f"Testing {branch_name}")
    print('='*60)

    # Checkout branch
    subprocess.run(["git", "checkout", branch_name], capture_output=True, text=True)

    # Run the test
    result = subprocess.run(
        ["uv", "run", "python", script_name],
        capture_output=True,
        text=True
    )

    # Parse output
    output_lines = result.stdout.strip().split('\n')

    # Extract key metrics
    metrics = {
        'branch': branch_name,
        'script': script_name,
        'success': False,
        'final_loss': None,
        'generation_quality': None,
        'output': result.stdout
    }

    for line in output_lines:
        if 'Final loss:' in line:
            try:
                metrics['final_loss'] = float(line.split(':')[1].strip())
            except:
                pass
        elif 'Success:' in line:
            metrics['success'] = 'True' in line
        elif '1. Direct' in line:
            # Check if generation is non-empty
            generation = line.split("'")[1] if "'" in line else ""
            metrics['generation_quality'] = 'good' if len(generation.strip()) > 0 else 'empty'

    return metrics

def main():
    print("COMPARISON OF SOFT PROMPT GENERATION APPROACHES")
    print("="*60)

    # Save current branch
    current_branch_result = subprocess.run(
        ["git", "branch", "--show-current"],
        capture_output=True,
        text=True
    )
    original_branch = current_branch_result.stdout.strip()

    approaches = [
        ("approach1-continuation", "approach1_continuation.py"),
        ("approach2-context", "approach2_context.py"),
        ("approach3-multiobjective", "approach3_multiobjective.py")
    ]

    results = []
    for branch, script in approaches:
        try:
            metrics = run_approach(branch, script)
            results.append(metrics)
        except Exception as e:
            print(f"Error testing {branch}: {e}")
            results.append({
                'branch': branch,
                'error': str(e),
                'success': False
            })

    # Return to original branch
    subprocess.run(["git", "checkout", original_branch], capture_output=True)

    # Analysis
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)

    print("\n📊 Loss Performance:")
    for r in results:
        if 'final_loss' in r and r['final_loss'] is not None:
            print(f"  {r['branch']}: {r['final_loss']:.4f}")

    print("\n📝 Generation Quality:")
    for r in results:
        if 'generation_quality' in r:
            quality = r['generation_quality']
            emoji = "✅" if quality == 'good' else "❌"
            print(f"  {r['branch']}: {emoji} {quality}")

    print("\n🏆 WINNER:")
    # Determine winner based on generation quality and loss
    best = None
    for r in results:
        if r.get('generation_quality') == 'good':
            if best is None or (r.get('final_loss', float('inf')) < best.get('final_loss', float('inf'))):
                best = r

    if best:
        print(f"  {best['branch']} - Successfully generates text with loss {best.get('final_loss', 'N/A')}")
        print("\n  Reasoning:")
        if 'approach1' in best['branch']:
            print("  - Trains soft prompts as continuation context")
            print("  - Avoids the EOS token problem")
            print("  - Generates fluent, repetitive but readable text")
        elif 'approach2' in best['branch']:
            print("  - Uses soft prompts with explicit context")
            print("  - Achieves very low loss")
            print("  - More flexible for different contexts")
        elif 'approach3' in best['branch']:
            print("  - Multi-objective training with diversity")
            print("  - Prevents embedding collapse")
            print("  - Most robust theoretically")
    else:
        print("  No clear winner - all approaches have issues")

    return best['branch'] if best else None

if __name__ == "__main__":
    winner = main()
    if winner:
        print(f"\nRecommendation: Merge {winner} into main branch")
        sys.exit(0)
    else:
        sys.exit(1)