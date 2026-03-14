"""Configuration for optimized prompting."""

import torch
from pydantic import BaseModel


class Config(BaseModel):
    """Configuration for optimized prompting pipeline."""

    model_name: str = "facebook/opt-125m"
    num_soft_tokens: int = 20
    learning_rate: float = 1e-2
    num_steps: int = 100
    device: str = "cpu"
    dtype: str = "float32"
    gcg_topk: int = 256
    gcg_batch_size: int = 512
    gcg_steps: int = 500

    @property
    def torch_device(self) -> torch.device:
        return torch.device(self.device)

    @property
    def torch_dtype(self) -> torch.dtype:
        return getattr(torch, self.dtype)
