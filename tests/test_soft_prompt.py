"""Tests for soft prompt optimizer."""

import torch
import pytest

from optimized_prompting.soft_prompt import SoftPromptOptimizer


class TestSoftPromptOptimizer:
    def test_embedding_shape(self, tiny_model, tiny_tokenizer, device):
        num_tokens = 5
        opt = SoftPromptOptimizer(tiny_model, tiny_tokenizer, num_tokens=num_tokens, device=device)
        assert opt.soft_embeddings.shape == (num_tokens, tiny_model.config.hidden_size)

    def test_model_params_frozen(self, tiny_model, tiny_tokenizer, device):
        opt = SoftPromptOptimizer(tiny_model, tiny_tokenizer, device=device)
        for param in tiny_model.parameters():
            assert not param.requires_grad

    def test_loss_decreases(self, tiny_model, tiny_tokenizer, device):
        opt = SoftPromptOptimizer(tiny_model, tiny_tokenizer, num_tokens=5, device=device)
        result = opt.optimize(target_text="Hello world", num_steps=30, lr=1e-2)
        # Loss should decrease from start to end
        assert result["final_loss"] < result["losses"][0]

    def test_get_embeddings_detached(self, tiny_model, tiny_tokenizer, device):
        num_tokens = 5
        opt = SoftPromptOptimizer(tiny_model, tiny_tokenizer, num_tokens=num_tokens, device=device)
        emb = opt.get_embeddings()
        assert not emb.requires_grad
        assert emb.shape == (num_tokens, tiny_model.config.hidden_size)

    def test_get_inputs_embeds_soft_only(self, tiny_model, tiny_tokenizer, device):
        num_tokens = 5
        opt = SoftPromptOptimizer(tiny_model, tiny_tokenizer, num_tokens=num_tokens, device=device)
        embeds = opt.get_inputs_embeds()
        assert embeds.shape == (1, num_tokens, tiny_model.config.hidden_size)

    def test_get_inputs_embeds_with_input(self, tiny_model, tiny_tokenizer, device):
        num_tokens = 5
        opt = SoftPromptOptimizer(tiny_model, tiny_tokenizer, num_tokens=num_tokens, device=device)
        input_ids = torch.tensor([1, 2, 3])
        embeds = opt.get_inputs_embeds(input_ids)
        assert embeds.shape == (1, num_tokens + 3, tiny_model.config.hidden_size)

    def test_forward_returns_loss(self, tiny_model, tiny_tokenizer, device):
        opt = SoftPromptOptimizer(tiny_model, tiny_tokenizer, num_tokens=5, device=device)
        target_ids = torch.tensor([1, 2, 3])
        from optimized_prompting.loss import make_labels
        # forward(input_ids=target_ids) creates seq of soft(5) + input(3) = 8
        # labels should also be length 8: -100 for soft tokens, real IDs for target
        labels = make_labels(5, target_ids)
        outputs = opt.forward(input_ids=target_ids, labels=labels)
        assert outputs.loss is not None

    def test_optimize_with_context(self, tiny_model, tiny_tokenizer, device):
        opt = SoftPromptOptimizer(tiny_model, tiny_tokenizer, num_tokens=5, device=device)
        result = opt.optimize(target_text="world", context_text="Hello", num_steps=10, lr=1e-2)
        assert len(result["losses"]) == 10
        assert result["best_loss"] <= result["losses"][0]
