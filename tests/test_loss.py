"""Tests for loss utilities."""

import torch

from optimized_prompting.loss import make_labels


class TestMakeLabels:
    def test_shape(self):
        target = torch.tensor([10, 20, 30])
        labels = make_labels(5, target)
        assert labels.shape == (8,)  # 5 + 3

    def test_ignore_prefix(self):
        target = torch.tensor([10, 20, 30])
        labels = make_labels(5, target)
        assert (labels[:5] == -100).all()

    def test_target_suffix(self):
        target = torch.tensor([10, 20, 30])
        labels = make_labels(5, target)
        assert labels[5:].tolist() == [10, 20, 30]

    def test_ignore_count_matches_num_prompt_tokens(self):
        for n in [0, 1, 10, 50]:
            target = torch.tensor([1, 2])
            labels = make_labels(n, target)
            assert (labels == -100).sum().item() == n

    def test_various_lengths(self):
        for num_prompt in [0, 1, 5, 20]:
            for target_len in [1, 3, 10]:
                target = torch.arange(target_len)
                labels = make_labels(num_prompt, target)
                assert labels.shape == (num_prompt + target_len,)
                assert (labels[:num_prompt] == -100).all()
                assert labels[num_prompt:].tolist() == list(range(target_len))

    def test_device_preserved(self):
        target = torch.tensor([1, 2, 3])
        labels = make_labels(3, target)
        assert labels.device == target.device
