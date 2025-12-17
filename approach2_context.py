#!/usr/bin/env python3
"""
Approach 2: Use soft prompts as context, not for direct prediction.
Train soft prompts to provide context that leads to correct continuation.
"""

import torch
import torch.nn as nn
from optimized_prompting import OptimizablePromptEmbeddings

class ContextOptimizer:
    """Optimize soft prompts to provide good context."""

    def __init__(self, embeddings, target_text, context_text, learning_rate=0.01, num_steps=100):
        self.embeddings = embeddings
        self.target_text = target_text
        self.context_text = context_text  # What comes after soft prompts
        self.learning_rate = learning_rate
        self.num_steps = num_steps

    def optimize(self):
        """Train soft prompts to make context predict target."""
        soft_opt = self.embeddings.soft_prompt_optimizer

        # Tokenize context and target
        context_tokens = self.embeddings.tokenizer(
            self.context_text, return_tensors="pt", add_special_tokens=False
        )["input_ids"].to(soft_opt.config.device)

        target_tokens = self.embeddings.tokenizer(
            self.target_text, return_tensors="pt", add_special_tokens=False
        )["input_ids"].to(soft_opt.config.device)

        optimizer = torch.optim.Adam([soft_opt.soft_embeddings], lr=self.learning_rate)

        losses = []
        for step in range(self.num_steps):
            optimizer.zero_grad()

            # Forward pass with soft prompts + context
            outputs = soft_opt.forward(input_ids=context_tokens)

            # Compute loss on predicting target after context
            # The soft prompts + context should predict the target
            logits = outputs.logits

            # We want the last token of (soft_prompts + context) to predict target
            if logits.shape[1] > soft_opt.num_tokens:
                # Get logits after soft prompts
                context_logits = logits[:, soft_opt.num_tokens:, :]

                # Create shifted targets (context predicts target)
                full_sequence = torch.cat([context_tokens, target_tokens], dim=1)
                targets = full_sequence[:, 1:]  # Shift by 1 for next-token prediction

                # Compute loss
                min_len = min(context_logits.shape[1], targets.shape[1])
                if min_len > 0:
                    loss = nn.CrossEntropyLoss()(
                        context_logits[:, :min_len].reshape(-1, logits.shape[-1]),
                        targets[:, :min_len].reshape(-1)
                    )
                else:
                    loss = torch.tensor(10.0, requires_grad=True)
            else:
                loss = torch.tensor(10.0, requires_grad=True)

            loss.backward()
            optimizer.step()

            losses.append(loss.item())

            if step % 10 == 0:
                print(f"Step {step}: Loss = {loss.item():.4f}")

        return losses

def test_approach2():
    print("Testing Approach 2: Context-based optimization")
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

    # Optimize with context
    context = "The capital of"
    target = " France is Paris"
    print(f"Context: '{context}'")
    print(f"Target: '{target}'")
    print("Goal: Soft prompts should make context predict target")

    ctx_opt = ContextOptimizer(
        embeddings, target, context,
        learning_rate=0.05,
        num_steps=50
    )
    losses = ctx_opt.optimize()

    print(f"\nFinal loss: {losses[-1]:.4f}")

    # Test generation
    print("\nGeneration tests:")

    # 1. Direct generation from soft prompts
    text = embeddings.generate(max_new_tokens=30, do_sample=False)
    print(f"1. Direct from soft prompts: '{text}'")

    # 2. Generation with context
    context_ids = embeddings.tokenizer(context, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    soft_opt = embeddings.soft_prompt_optimizer
    outputs = soft_opt.forward(input_ids=context_ids)

    # Generate from the combined embeddings
    generated_ids = embeddings.model.generate(
        inputs_embeds=outputs.hidden_states[-1],
        max_new_tokens=10,
        do_sample=False,
        pad_token_id=1
    )

    # Decode skipping soft prompt positions
    if generated_ids.shape[1] > soft_opt.num_tokens:
        text = embeddings.tokenizer.decode(generated_ids[0][soft_opt.num_tokens:], skip_special_tokens=True)
    else:
        text = embeddings.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    print(f"2. With context '{context}': '{text}'")

    return losses[-1] < 2.0  # Success if loss is reasonable

if __name__ == "__main__":
    success = test_approach2()
    print(f"\nSuccess: {success}")