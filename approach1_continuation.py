#!/usr/bin/env python3
"""
Approach 1: Train soft prompts to generate continuations, not exact targets.
Instead of training to output the target directly, train to be a good context for generating the target.
"""

import torch
import torch.nn as nn
from optimized_prompting import OptimizablePromptEmbeddings

class ContinuationOptimizer:
    """Optimize soft prompts to generate good continuations."""

    def __init__(self, embeddings, target_text, learning_rate=0.01, num_steps=100):
        self.embeddings = embeddings
        self.target_text = target_text
        self.learning_rate = learning_rate
        self.num_steps = num_steps

    def optimize(self):
        """Train soft prompts to be good context for continuation."""
        soft_opt = self.embeddings.soft_prompt_optimizer

        # Tokenize target as continuation (not as direct prediction)
        target_tokens = self.embeddings.tokenizer(
            self.target_text, return_tensors="pt"
        )["input_ids"].to(soft_opt.config.device)

        optimizer = torch.optim.Adam([soft_opt.soft_embeddings], lr=self.learning_rate)

        losses = []
        for step in range(self.num_steps):
            optimizer.zero_grad()

            # Forward pass - use soft prompts as context, predict target as continuation
            outputs = soft_opt.forward(input_ids=target_tokens[:, :-1])  # Use target as input

            # Compute loss on predicting next tokens
            logits = outputs.logits[:, soft_opt.num_tokens:, :]  # Skip soft prompt positions
            targets = target_tokens[:, 1:]  # Shift targets

            if logits.shape[1] > 0 and targets.shape[1] > 0:
                min_len = min(logits.shape[1], targets.shape[1])
                loss = nn.CrossEntropyLoss()(
                    logits[:, :min_len].reshape(-1, logits.shape[-1]),
                    targets[:, :min_len].reshape(-1)
                )
            else:
                # Fallback to original approach
                loss = soft_opt.compute_loss(outputs, target_tokens)

            loss.backward()
            optimizer.step()

            losses.append(loss.item())

            if step % 10 == 0:
                print(f"Step {step}: Loss = {loss.item():.4f}")

        return losses

def test_approach1():
    print("Testing Approach 1: Continuation-based optimization")
    print("-" * 50)

    device = torch.device("cpu")

    # Create model
    embeddings = OptimizablePromptEmbeddings.from_text(
        text="Initial",
        model_name="facebook/opt-125m",
        device=device
    )

    # Enable soft prompts
    embeddings.enable_soft_prompts(num_tokens=10)

    # Optimize for continuation
    target = "The capital of France is Paris"
    print(f"Target: '{target}'")

    cont_opt = ContinuationOptimizer(
        embeddings, target,
        learning_rate=0.05,
        num_steps=50
    )
    losses = cont_opt.optimize()

    print(f"\nFinal loss: {losses[-1]:.4f}")

    # Test generation
    print("\nGeneration tests:")

    # 1. Direct generation
    text = embeddings.generate(max_new_tokens=30, do_sample=False)
    print(f"1. Direct: '{text}'")

    # 2. With prompt continuation
    soft_opt = embeddings.soft_prompt_optimizer
    prompt_tokens = embeddings.tokenizer("The capital of", add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    outputs = soft_opt.forward(input_ids=prompt_tokens)

    generated_ids = embeddings.model.generate(
        inputs_embeds=outputs.hidden_states[-1][:, soft_opt.num_tokens:, :],
        max_new_tokens=10,
        do_sample=False,
        pad_token_id=1
    )
    text = embeddings.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    print(f"2. With prompt: '{text}'")

    return losses[-1] < 2.0  # Success if loss is reasonable

if __name__ == "__main__":
    success = test_approach1()
    print(f"\nSuccess: {success}")