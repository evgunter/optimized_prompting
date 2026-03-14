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
        result_ids, losses = gcg_search(
            tiny_model, tiny_tokenizer, initial_ids, target_ids,
            topk=16, batch_size=8, num_steps=3,
        )
        assert (result_ids >= 0).all()
        assert (result_ids < vocab_size).all()

    def test_output_shape(self, tiny_model, tiny_tokenizer):
        initial_ids = torch.randint(0, tiny_model.config.vocab_size, (5,))
        target_ids = tiny_tokenizer.encode("Hello", return_tensors="pt", add_special_tokens=False).squeeze(0)
        result_ids, losses = gcg_search(
            tiny_model, tiny_tokenizer, initial_ids, target_ids,
            topk=16, batch_size=8, num_steps=3,
        )
        assert result_ids.shape == initial_ids.shape

    def test_loss_decreases(self, tiny_model, tiny_tokenizer):
        initial_ids = torch.randint(0, tiny_model.config.vocab_size, (5,))
        target_ids = tiny_tokenizer.encode("Hello world", return_tensors="pt", add_special_tokens=False).squeeze(0)
        result_ids, losses = gcg_search(
            tiny_model, tiny_tokenizer, initial_ids, target_ids,
            topk=32, batch_size=16, num_steps=10,
        )
        # Loss should generally decrease (compare first to last)
        assert losses[-1] <= losses[0]

    def test_loss_history_length(self, tiny_model, tiny_tokenizer):
        num_steps = 5
        initial_ids = torch.randint(0, tiny_model.config.vocab_size, (3,))
        target_ids = tiny_tokenizer.encode("Hi", return_tensors="pt", add_special_tokens=False).squeeze(0)
        _, losses = gcg_search(
            tiny_model, tiny_tokenizer, initial_ids, target_ids,
            topk=16, batch_size=8, num_steps=num_steps,
        )
        assert len(losses) == num_steps
