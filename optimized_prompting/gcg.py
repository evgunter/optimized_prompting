"""GCG (Greedy Coordinate Gradient) discrete token search."""

from collections.abc import Generator

import torch
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from optimized_prompting.loss import make_labels


def nearest_neighbor_decode(soft_embeddings: Tensor, embed_matrix: Tensor) -> Tensor:
    """Find the closest vocabulary token for each soft embedding vector.

    Uses Euclidean (L2) nearest-neighbor search, computed efficiently via the
    identity ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b, which means minimising
    L2 distance is equivalent to maximising the expression  2 a.b - ||b||^2.

    Args:
        soft_embeddings: (num_tokens, hidden_size) continuous embeddings.
        embed_matrix: (vocab_size, hidden_size) the model's embedding matrix.

    Returns:
        (num_tokens,) tensor of token IDs.
    """
    # (num_tokens, vocab_size) dot products
    dots = soft_embeddings @ embed_matrix.T
    # ||embed||^2 for each vocab entry: (vocab_size,)
    embed_sq = (embed_matrix * embed_matrix).sum(dim=-1)
    # Maximise 2*dot - ||embed||^2  <=>  minimise ||soft - embed||^2
    scores = 2.0 * dots - embed_sq.unsqueeze(0)
    return scores.argmax(dim=-1)


def gcg_search(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    initial_ids: Tensor,
    target_ids: Tensor,
    context_ids: Tensor | None = None,
    topk: int = 256,
    batch_size: int = 512,
    num_steps: int = 500,
    start_step: int = 0,
) -> Generator[dict, None, None]:
    """Run GCG search to find discrete tokens that minimize generation loss.

    Implements Algorithm 1 from Zou et al. 2023.

    Yields a dict at each step with the current state. All printing and
    file I/O is the caller's responsibility.

    During the loop, each yielded dict shows the state BEFORE replacement
    at that step. After the loop, a final dict is yielded with ``final=True``
    containing the post-replacement token IDs (its loss is carried over from
    the last iteration).

    Args:
        model: HuggingFace causal LM.
        tokenizer: Corresponding tokenizer.
        initial_ids: (num_prompt_tokens,) initial token IDs to optimize.
        target_ids: (num_target_tokens,) target token IDs.
        context_ids: Optional (num_context_tokens,) context token IDs placed between prompt and target.
        topk: Number of top candidate tokens per position.
        batch_size: Number of candidates to evaluate per step.
        num_steps: Number of optimization steps.
        start_step: Offset added to yielded step numbers (for checkpoint resumption).

    Yields:
        Dict with keys: step, loss, token_ids, text.
        The final yielded dict also has ``final: True``.
    """
    device = next(model.parameters()).device
    embed_layer = model.get_input_embeddings()
    assert embed_layer is not None
    embed_matrix: Tensor = embed_layer.weight.detach()  # type: ignore[union-attr]  # (vocab_size, hidden_size)

    current_ids = initial_ids.clone().to(device)
    target_ids = target_ids.to(device)
    if context_ids is not None:
        context_ids = context_ids.to(device)

    num_prompt = len(current_ids)
    num_optim = num_prompt  # all prompt positions are modifiable
    loss_history: list[float] = []

    for step in range(num_steps):
        # Step 1: Embed current tokens with grad enabled
        token_embeds = embed_layer(current_ids.unsqueeze(0))  # (1, num_prompt, hidden)
        token_embeds = token_embeds.detach().requires_grad_(True)

        # Build full input: [prompt_embeds, context_embeds (optional), target_embeds]
        parts = [token_embeds]
        if context_ids is not None:
            parts.append(embed_layer(context_ids.unsqueeze(0)))
        target_embeds = embed_layer(target_ids.unsqueeze(0))
        parts.append(target_embeds)
        full_embeds = torch.cat(parts, dim=1)

        # Build labels
        num_non_target = full_embeds.shape[1] - len(target_ids)
        labels = make_labels(num_non_target, target_ids).unsqueeze(0)

        # Step 2: Forward pass
        outputs = model(inputs_embeds=full_embeds, labels=labels, use_cache=False)
        loss = outputs.loss
        assert loss is not None
        loss_val = loss.item()
        loss_history.append(loss_val)

        decoded_text = tokenizer.decode(current_ids, skip_special_tokens=True)
        yield {
            "step": start_step + step,
            "loss": loss_val,
            "token_ids": current_ids.tolist(),
            "text": decoded_text,
        }

        # Step 3: Backward to get gradients w.r.t. prompt embeddings
        loss.backward()
        grad_embeds = token_embeds.grad
        assert grad_embeds is not None  # (1, num_prompt, hidden)

        # Step 4: Project gradients onto vocabulary
        # grad_tokens[i] = grad_embeds[0, i] @ embed_matrix.T -> (num_prompt, vocab_size)
        grad_tokens = grad_embeds.squeeze(0) @ embed_matrix.T  # (num_prompt, vocab_size)

        # Top-k tokens with most negative gradient (most promising substitutions)
        topk_tokens = (-grad_tokens).topk(topk, dim=-1).indices  # (num_prompt, topk)

        # Step 5: Sample B candidates
        # Each candidate: pick random position, pick random token from its top-k
        candidates = current_ids.unsqueeze(0).expand(batch_size, -1).clone()  # (B, num_prompt)
        positions = torch.randint(0, num_optim, (batch_size,), device=device)
        token_choices = torch.randint(0, topk, (batch_size,), device=device)

        for b in range(batch_size):
            pos = positions[b]
            candidates[b, pos] = topk_tokens[pos, token_choices[b]]

        # Step 6: Evaluate candidates in chunks
        chunk_size = min(32, batch_size)
        all_losses = []

        with torch.no_grad():
            for chunk_start in range(0, batch_size, chunk_size):
                chunk_end = min(chunk_start + chunk_size, batch_size)
                chunk_ids = candidates[chunk_start:chunk_end]  # (chunk, num_prompt)
                chunk_bs = chunk_ids.shape[0]

                chunk_embeds = embed_layer(chunk_ids)  # (chunk, num_prompt, hidden)

                parts = [chunk_embeds]
                if context_ids is not None:
                    ctx = embed_layer(context_ids.unsqueeze(0)).expand(chunk_bs, -1, -1)
                    parts.append(ctx)
                tgt = embed_layer(target_ids.unsqueeze(0)).expand(chunk_bs, -1, -1)
                parts.append(tgt)
                chunk_full = torch.cat(parts, dim=1)

                chunk_labels = labels.expand(chunk_bs, -1)

                out = model(inputs_embeds=chunk_full, labels=chunk_labels, use_cache=False)
                # Compute per-example loss manually since HF averages over the batch
                logits = out.logits
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = chunk_labels[:, 1:].contiguous()

                loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
                per_token_loss = loss_fn(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                )
                per_token_loss = per_token_loss.view(chunk_bs, -1)

                # Mask out -100 positions
                mask = shift_labels != -100
                per_example_loss = (per_token_loss * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)
                all_losses.append(per_example_loss)

        all_losses = torch.cat(all_losses)  # (B,)

        # Step 7: Keep the best candidate
        best_idx = all_losses.argmin()
        current_ids = candidates[best_idx].clone()

    # Yield final state after the last replacement (same step as last iteration,
    # since this represents the result of that iteration's replacement)
    final_text = tokenizer.decode(current_ids, skip_special_tokens=True)
    yield {
        "step": start_step + num_steps - 1,
        "loss": loss_history[-1],
        "token_ids": current_ids.tolist(),
        "text": final_text,
        "final": True,
    }
