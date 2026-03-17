"""Tests for GCG discrete token search."""

import torch
import pytest

from optimized_prompting.gcg import nearest_neighbor_decode, gcg_search


class TestNearestNeighborDecode:
    def test_recovers_original_tokens(self, tiny_model):
        """Embedding then nearest-neighbor decoding should recover original token IDs."""
        embed_matrix = tiny_model.get_input_embeddings().weight.detach()
        # Pick some token IDs
        token_ids = torch.tensor([10, 50, 100, 200])
        embeddings = embed_matrix[token_ids]
        recovered = nearest_neighbor_decode(embeddings, embed_matrix)
        assert recovered.tolist() == token_ids.tolist()

    def test_output_shape(self, tiny_model):
        embed_matrix = tiny_model.get_input_embeddings().weight.detach()
        soft = torch.randn(7, embed_matrix.shape[1])
        result = nearest_neighbor_decode(soft, embed_matrix)
        assert result.shape == (7,)

    def test_valid_token_ids(self, tiny_model):
        embed_matrix = tiny_model.get_input_embeddings().weight.detach()
        vocab_size = embed_matrix.shape[0]
        soft = torch.randn(5, embed_matrix.shape[1])
        result = nearest_neighbor_decode(soft, embed_matrix)
        assert (result >= 0).all()
        assert (result < vocab_size).all()


class TestGCGSearch:
    def test_output_valid_ids(self, tiny_model, tiny_tokenizer):
        vocab_size = tiny_model.config.vocab_size
        initial_ids = torch.randint(0, vocab_size, (5,))
        target_ids = tiny_tokenizer.encode("Hello", return_tensors="pt", add_special_tokens=False).squeeze(0)
        steps = list(gcg_search(
            tiny_model, tiny_tokenizer, initial_ids, target_ids,
            topk=16, batch_size=8, num_steps=3,
        ))
        # Last entry is the final result
        result_ids = torch.tensor(steps[-1]["token_ids"])
        assert (result_ids >= 0).all()
        assert (result_ids < vocab_size).all()

    def test_output_shape(self, tiny_model, tiny_tokenizer):
        initial_ids = torch.randint(0, tiny_model.config.vocab_size, (5,))
        target_ids = tiny_tokenizer.encode("Hello", return_tensors="pt", add_special_tokens=False).squeeze(0)
        steps = list(gcg_search(
            tiny_model, tiny_tokenizer, initial_ids, target_ids,
            topk=16, batch_size=8, num_steps=3,
        ))
        result_ids = torch.tensor(steps[-1]["token_ids"])
        assert result_ids.shape == initial_ids.shape

    def test_loss_decreases(self, tiny_model, tiny_tokenizer):
        initial_ids = torch.randint(0, tiny_model.config.vocab_size, (5,))
        target_ids = tiny_tokenizer.encode("Hello world", return_tensors="pt", add_special_tokens=False).squeeze(0)
        steps = list(gcg_search(
            tiny_model, tiny_tokenizer, initial_ids, target_ids,
            topk=32, batch_size=16, num_steps=10,
        ))
        losses = [s["loss"] for s in steps]
        # Loss should generally decrease (compare first to last)
        assert losses[-1] <= losses[0]

    def test_step_count(self, tiny_model, tiny_tokenizer):
        num_steps = 5
        initial_ids = torch.randint(0, tiny_model.config.vocab_size, (3,))
        target_ids = tiny_tokenizer.encode("Hi", return_tensors="pt", add_special_tokens=False).squeeze(0)
        steps = list(gcg_search(
            tiny_model, tiny_tokenizer, initial_ids, target_ids,
            topk=16, batch_size=8, num_steps=num_steps,
        ))
        assert len(steps) == num_steps
        assert [s["step"] for s in steps] == list(range(num_steps))

    def test_yields_post_replacement_state(self, tiny_model, tiny_tokenizer):
        """Each yielded entry should contain post-replacement token_ids."""
        num_steps = 3
        initial_ids = torch.randint(0, tiny_model.config.vocab_size, (5,))
        target_ids = tiny_tokenizer.encode("Hi", return_tensors="pt", add_special_tokens=False).squeeze(0)
        steps = list(gcg_search(
            tiny_model, tiny_tokenizer, initial_ids, target_ids,
            topk=16, batch_size=8, num_steps=num_steps,
        ))
        assert len(steps) == num_steps
        # Each step should differ from the previous by exactly 1 token
        for i in range(1, len(steps)):
            diffs = sum(1 for a, b in zip(steps[i-1]["token_ids"], steps[i]["token_ids"]) if a != b)
            assert diffs <= 1
        # First step should differ from initial by exactly 1 token
        diffs = sum(1 for a, b in zip(initial_ids.tolist(), steps[0]["token_ids"]) if a != b)
        assert diffs == 1

    def test_resume_produces_correct_continuation(self, tiny_model, tiny_tokenizer):
        """Resuming from step N's token_ids at start_step=N+1 should not duplicate data."""
        torch.manual_seed(42)
        initial_ids = torch.randint(0, tiny_model.config.vocab_size, (5,))
        target_ids = tiny_tokenizer.encode("Hi", return_tensors="pt", add_special_tokens=False).squeeze(0)

        # Run 5 steps
        torch.manual_seed(42)
        steps = list(gcg_search(
            tiny_model, tiny_tokenizer, initial_ids, target_ids,
            topk=16, batch_size=8, num_steps=5,
        ))

        # Resume from step 2's output
        resume_ids = torch.tensor(steps[2]["token_ids"])
        torch.manual_seed(99)  # different seed — just checking structure, not exact match
        resumed = list(gcg_search(
            tiny_model, tiny_tokenizer, resume_ids, target_ids,
            topk=16, batch_size=8, num_steps=2, start_step=3,
        ))

        assert len(resumed) == 2
        assert resumed[0]["step"] == 3
        assert resumed[1]["step"] == 4
        # Step 3 should differ from the resume point by exactly 1 token
        diffs = sum(1 for a, b in zip(steps[2]["token_ids"], resumed[0]["token_ids"]) if a != b)
        assert diffs == 1
