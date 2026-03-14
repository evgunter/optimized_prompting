"""Shared loss utilities."""

import torch
from torch import Tensor


def make_labels(num_prompt_tokens: int, target_ids: Tensor) -> Tensor:
    """Build a label tensor: -100 (ignore) for prompt positions, real IDs for target.

    Args:
        num_prompt_tokens: Number of prompt tokens to mask with -100.
        target_ids: 1-D tensor of target token IDs.

    Returns:
        1-D label tensor of length num_prompt_tokens + len(target_ids).
    """
    ignore = torch.full((num_prompt_tokens,), -100, dtype=torch.long, device=target_ids.device)
    return torch.cat([ignore, target_ids])
