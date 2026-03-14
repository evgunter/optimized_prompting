"""Shared test fixtures."""

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@pytest.fixture(scope="session")
def tiny_model():
    """Load tiny-gpt2 model for testing (~2MB)."""
    model = AutoModelForCausalLM.from_pretrained("sshleifer/tiny-gpt2")
    model.eval()
    return model


@pytest.fixture(scope="session")
def tiny_tokenizer():
    """Load tiny-gpt2 tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained("sshleifer/tiny-gpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


@pytest.fixture(scope="session")
def device():
    """Return the test device."""
    return torch.device("cpu")
