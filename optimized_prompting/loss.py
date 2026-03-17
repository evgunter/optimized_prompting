"""Shared loss utilities."""

import torch
from torch import Tensor
from transformers import PreTrainedModel


def prompt_loss(model: PreTrainedModel, prompt_ids: Tensor, target_ids: Tensor) -> float:
    """Evaluate the loss of prompt_ids on target_ids.

    Args:
        model: HuggingFace causal LM.
        prompt_ids: 1-D tensor of prompt token IDs.
        target_ids: 1-D tensor of target token IDs.

    Returns:
        Scalar loss value.
    """
    device = next(model.parameters()).device
    prompt_ids = prompt_ids.to(device)
    target_ids = target_ids.to(device)

    input_ids = torch.cat([prompt_ids, target_ids]).unsqueeze(0)
    labels = make_labels(len(prompt_ids), target_ids).unsqueeze(0)

    with torch.no_grad():
        out = model(input_ids=input_ids, labels=labels, use_cache=False)
    return out.loss.item()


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
