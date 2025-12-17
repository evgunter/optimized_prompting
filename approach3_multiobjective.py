#!/usr/bin/env python3
"""
Approach 3: Multi-objective training.
Train soft prompts with multiple objectives:
1. Generate the target text
2. But also maintain fluency for longer generation
"""

import torch
import torch.nn as nn
from optimized_prompting import OptimizablePromptEmbeddings

class MultiObjectiveOptimizer:
    """Optimize soft prompts with multiple objectives."""

    def __init__(self, embeddings, target_text, learning_rate=0.01, num_steps=100):
        self.embeddings = embeddings
        self.target_text = target_text
        self.learning_rate = learning_rate
        self.num_steps = num_steps

    def optimize(self):
        """Train soft prompts with multiple objectives."""
        soft_opt = self.embeddings.soft_prompt_optimizer

        # Tokenize target
        target_tokens = self.embeddings.tokenizer(
            self.target_text, return_tensors="pt"
        )["input_ids"].to(soft_opt.config.device)

        # Also create a fluency prompt
        fluency_text = " is an important"
        fluency_tokens = self.embeddings.tokenizer(
            fluency_text, return_tensors="pt", add_special_tokens=False
        )["input_ids"].to(soft_opt.config.device)

        optimizer = torch.optim.Adam([soft_opt.soft_embeddings], lr=self.learning_rate)

        losses = []
        for step in range(self.num_steps):
            optimizer.zero_grad()

            total_loss = 0.0

            # Objective 1: Generate target text
            outputs = soft_opt.forward()
            target_loss = soft_opt.compute_loss(outputs, target_tokens)
            total_loss += target_loss

            # Objective 2: Maintain fluency (generate something reasonable)
            # Use soft prompts with continuation
            outputs_fluency = soft_opt.forward(input_ids=fluency_tokens)
            logits = outputs_fluency.logits

            # Compute perplexity-like loss for fluency
            if logits.shape[1] > soft_opt.num_tokens:
                fluency_logits = logits[:, soft_opt.num_tokens:-1, :]
                fluency_targets = fluency_tokens[:, 1:]

                if fluency_logits.shape[1] > 0 and fluency_targets.shape[1] > 0:
                    min_len = min(fluency_logits.shape[1], fluency_targets.shape[1])
                    fluency_loss = nn.CrossEntropyLoss()(
                        fluency_logits[:, :min_len].reshape(-1, logits.shape[-1]),
                        fluency_targets[:, :min_len].reshape(-1)
                    )
                    total_loss += 0.1 * fluency_loss  # Weight fluency less

            # Objective 3: Diversity regularization (prevent collapse)
            # Penalize if all soft embeddings become too similar
            embed_distances = torch.pdist(soft_opt.soft_embeddings)
            diversity_loss = -embed_distances.mean() * 0.01  # Negative because we want diversity
            total_loss += diversity_loss

            total_loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_([soft_opt.soft_embeddings], max_norm=1.0)

            optimizer.step()

            losses.append(total_loss.item())

            if step % 10 == 0:
                print(f"Step {step}: Loss = {total_loss.item():.4f} (target: {target_loss.item():.4f})")

        return losses

def test_approach3():
    print("Testing Approach 3: Multi-objective optimization")
    print("-" * 50)

    device = torch.device("cpu")

    # Create model
    embeddings = OptimizablePromptEmbeddings.from_text(
        text="Initial",
        model_name="facebook/opt-125m",
        device=device
    )

    # Enable soft prompts
    embeddings.enable_soft_prompts(num_tokens=15)

    # Optimize with multiple objectives
    target = "The capital of France is Paris"
    print(f"Target: '{target}'")
    print("Objectives: 1) Generate target, 2) Maintain fluency, 3) Diversity")

    multi_opt = MultiObjectiveOptimizer(
        embeddings, target,
        learning_rate=0.05,
        num_steps=60
    )
    losses = multi_opt.optimize()

    print(f"\nFinal loss: {losses[-1]:.4f}")

    # Test generation
    print("\nGeneration tests:")

    # 1. Direct generation
    text = embeddings.generate(max_new_tokens=30, do_sample=False)
    print(f"1. Direct (greedy): '{text}'")

    # 2. With temperature
    text = embeddings.generate(max_new_tokens=30, do_sample=True, temperature=0.7)
    print(f"2. With temperature=0.7: '{text}'")

    # 3. Test fluency with continuation
    continuation = " and the country"
    cont_ids = embeddings.tokenizer(continuation, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    soft_opt = embeddings.soft_prompt_optimizer
    outputs = soft_opt.forward(input_ids=cont_ids)

    generated_ids = embeddings.model.generate(
        inputs_embeds=outputs.hidden_states[-1],
        max_new_tokens=15,
        do_sample=False,
        pad_token_id=1
    )

    if generated_ids.shape[1] > soft_opt.num_tokens:
        text = embeddings.tokenizer.decode(generated_ids[0][soft_opt.num_tokens:], skip_special_tokens=True)
    else:
        text = embeddings.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    print(f"3. With continuation '{continuation}': '{text}'")

    # 4. Check diversity of embeddings
    soft_embeds = soft_opt.get_soft_embeddings()
    distances = torch.pdist(soft_embeds)
    print(f"\n4. Embedding diversity (mean pairwise distance): {distances.mean().item():.4f}")

    return losses[-1] < 2.0  # Success if loss is reasonable

if __name__ == "__main__":
    success = test_approach3()
    print(f"\nSuccess: {success}")